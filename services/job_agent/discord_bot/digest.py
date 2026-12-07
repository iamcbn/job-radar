from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

from services.job_agent.agents.comp_router import (
    ROUTE_PATH_A,
    ROUTE_PATH_B,
    ROUTE_PATH_C,
    ROUTE_UNDISCLOSED,
)

logger = logging.getLogger(__name__)

COLOR_PATH_A = 0x2ECC71       # Green
COLOR_UNDISCLOSED = 0x3498DB  # Blue
COLOR_PATH_B = 0x9B59B6       # Purple
COLOR_PATH_C = 0x1ABC9C       # Teal (Research & Fellowships)
COLOR_CAUTION = 0xF1C40F      # Yellow (40 <= trust <= 70)

_DIGEST_ROUTES = {ROUTE_PATH_A, ROUTE_UNDISCLOSED, ROUTE_PATH_B, ROUTE_PATH_C}
_ROUTE_PRIORITY = {
    ROUTE_PATH_A: 0,
    ROUTE_UNDISCLOSED: 1,
    ROUTE_PATH_B: 2,
    ROUTE_PATH_C: 3,
}

MAX_FIELD_CHARS = 1024
MAX_EMBED_CHARS = 6000


def _truncate(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)].rstrip() + "..."


def _embed_char_count(embed: dict[str, Any]) -> int:
    total = len(embed.get("title", "")) + len(embed.get("description", ""))
    footer = embed.get("footer") or {}
    total += len(footer.get("text", ""))
    for field in embed.get("fields", []):
        total += len(field.get("name", "")) + len(field.get("value", ""))
    return total


def _pick_color(item: dict[str, Any]) -> int:
    if item.get("caution_trust"):
        return COLOR_CAUTION
    route = item.get("route")
    if route == ROUTE_PATH_A:
        return COLOR_PATH_A
    if route == ROUTE_UNDISCLOSED:
        return COLOR_UNDISCLOSED
    if route == ROUTE_PATH_C:
        return COLOR_PATH_C
    return COLOR_PATH_B


def build_digest_embed(item: dict[str, Any]) -> dict[str, Any]:
    """Build a single Discord Embed card obeying 1,024-char field and 6,000-char embed caps."""
    route = str(item.get("route") or "")
    caution = bool(item.get("caution_trust"))
    badge = f"{route} | Caution Trust" if caution else route

    title_line = _truncate(f"[{badge}] {item.get('title', '')} — {item.get('company', '')}", 256)
    trust_score = item.get("trust_score", 0)
    repost_count = item.get("repost_count", 0)
    fit_score = item.get("fit_score", 0)
    auth_tag = item.get("auth_tag") or "review_unclear"
    safe_comp = str(item.get("safe_comp_label") or "Comp undisclosed")
    signals = [str(s) for s in (item.get("path_b_signals") or []) if s]
    missing = [str(s) for s in (item.get("missing_skills") or []) if s]

    fields: list[dict[str, Any]] = [
        {
            "name": "Trust & Reposts",
            "value": _truncate(f"`{trust_score}/100` | reposts `{repost_count}`", MAX_FIELD_CHARS),
            "inline": True,
        },
        {
            "name": "Fit & Auth",
            "value": _truncate(f"`{fit_score}/100` | `{auth_tag}`", MAX_FIELD_CHARS),
            "inline": True,
        },
        {
            "name": "Comp & Upside",
            "value": _truncate(
                f"{safe_comp}" + (f"\nUpside: {', '.join(signals)}" if signals else ""),
                MAX_FIELD_CHARS,
            ),
            "inline": False,
        },
        {
            "name": "Missing Skills",
            "value": _truncate(", ".join(missing) if missing else "None flagged", MAX_FIELD_CHARS),
            "inline": False,
        },
    ]

    url = str(item.get("url") or "").strip()
    draft = item.get("draft") or {}
    linkedin_q = str(draft.get("linkedin_search_query") or "").strip()
    links_val = f"[Apply here]({url})" if url else "No URL"
    if linkedin_q:
        links_val += f"\nLinkedIn query: `{linkedin_q}`"
    fields.append({"name": "Links", "value": _truncate(links_val, MAX_FIELD_CHARS), "inline": False})

    bullets = draft.get("bullets") or []
    outreach = str(draft.get("outreach_message") or "").strip()
    if bullets or outreach:
        preview_lines = [f"• {b.get('text', b) if isinstance(b, dict) else b}" for b in bullets[:3]]
        if outreach:
            preview_lines.append(f"\n**Outreach:** {outreach}")
        fields.append(
            {
                "name": "Tailored Preview",
                "value": _truncate("\n".join(preview_lines), MAX_FIELD_CHARS),
                "inline": False,
            }
        )

    embed: dict[str, Any] = {
        "title": title_line,
        "url": url or None,
        "color": _pick_color(item),
        "fields": fields,
        "footer": {"text": f"Job ID #{item.get('job_id')} | {item.get('source', 'ats')}"},
    }
    if not embed["url"]:
        embed.pop("url")

    while _embed_char_count(embed) > MAX_EMBED_CHARS and embed["fields"]:
        embed["fields"].pop()
    return embed


def build_digest_components(job_id: int, route: str = "") -> list[dict[str, Any]]:
    """Build Discord ActionRow (type 1) with triage buttons (type 2) for a digest card."""
    buttons: list[dict[str, Any]] = [
        {"type": 2, "style": 3, "label": "Approve & Draft", "custom_id": f"approve:{job_id}"[:100]},
    ]
    if route == ROUTE_PATH_B:
        buttons.append(
            {"type": 2, "style": 1, "label": "Path B — Keep", "custom_id": f"pathb_keep:{job_id}"[:100]}
        )
    elif route == ROUTE_PATH_C:
        buttons.append(
            {"type": 2, "style": 1, "label": "Path C — Keep", "custom_id": f"pathc_keep:{job_id}"[:100]}
        )
    buttons.extend(
        [
            {"type": 2, "style": 2, "label": "Skip", "custom_id": f"skip:{job_id}"[:100]},
            {"type": 2, "style": 4, "label": "Flag Fake", "custom_id": f"flag_fake:{job_id}"[:100]},
        ]
    )
    return [{"type": 1, "components": buttons}]


def build_outreach_components(job_id: int) -> list[dict[str, Any]]:
    """Build Discord ActionRow with follow-up CRM buttons for an #outreach card."""
    return [
        {
            "type": 1,
            "components": [
                {
                    "type": 2,
                    "style": 3,
                    "label": "Mark Outreach Sent",
                    "custom_id": f"outreach_sent:{job_id}"[:100],
                },
                {
                    "type": 2,
                    "style": 1,
                    "label": "Got Reply",
                    "custom_id": f"outreach_replied:{job_id}"[:100],
                },
            ],
        }
    ]


def build_digest_embeds(
    items: list[dict[str, Any]],
    max_cards: int = 10,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Filter to digest-worthy routes, rank Path A > Undisclosed > Path B > Path C, and cap at max_cards."""
    eligible = [item for item in items if item.get("route") in _DIGEST_ROUTES]
    eligible.sort(
        key=lambda x: (
            1 if x.get("caution_trust") else 0,
            _ROUTE_PRIORITY.get(str(x.get("route")), 9),
            -(int(x.get("fit_score") or 0)),
        )
    )
    selected = eligible[:max_cards]
    return [build_digest_embed(item) for item in selected], [int(item["job_id"]) for item in selected]


def format_alerts_telemetry(telemetry: dict[str, Any]) -> str:
    """Format compact daily run summary for #alerts (never includes private comp figures)."""
    apply_total = int(telemetry.get("apply_path_a", 0)) + int(telemetry.get("apply_undisclosed", 0))
    return (
        "[job-radar] daily scoring complete\n"
        f"shortlisted {telemetry.get('shortlisted', 0)} | "
        f"dropped (<40) {telemetry.get('dropped_low_trust', 0)} | "
        f"Apply {apply_total} (Path A {telemetry.get('apply_path_a', 0)}, "
        f"Undisclosed {telemetry.get('apply_undisclosed', 0)}) | "
        f"Path B {telemetry.get('path_b', 0)} | "
        f"Path C {telemetry.get('path_c', 0)} | "
        f"Stretch {telemetry.get('stretch', 0)} | "
        f"GPU {float(telemetry.get('gpu_wall_seconds', 0.0)):.2f}s | "
        f"grounding failures {telemetry.get('grounding_failures', 0)}"
    )


async def _post_discord_with_retry(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    max_retries: int = 3,
    method: str = "POST",
    data: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
) -> None:
    req_kwargs: dict[str, Any] = {"data": data, "files": files} if files is not None else {"json": payload}
    for attempt in range(max_retries + 1):
        resp = await client.request(method, url, headers=headers, timeout=15.0, **req_kwargs)
        if resp.status_code != 429:
            resp.raise_for_status()
            return
        retry_after = 1.0
        header_val = resp.headers.get("Retry-After")
        if header_val:
            try:
                retry_after = float(header_val)
            except ValueError:
                pass
        else:
            try:
                retry_after = float(resp.json().get("retry_after", 1.0))
            except Exception:
                pass
        if attempt == max_retries:
            resp.raise_for_status()
        await asyncio.sleep(max(0.1, retry_after))


async def send_discord_embeds(
    bot_token: str,
    channel_id: str,
    embeds: list[dict[str, Any]],
    *,
    components_list: list[list[dict[str, Any]]] | None = None,
    attachment: tuple[str, bytes, str] | None = None,
    attachments: list[tuple[str, bytes, str]] | None = None,
    batch_size: int = 2,
    delay_seconds: float = 0.5,
    client: httpx.AsyncClient | None = None,
) -> int:
    """Send 1-2 embeds (or 1 embed + components/attachments when interactive) with 429 Retry-After handling."""
    if not embeds:
        return 0
    if components_list is not None and len(components_list) != len(embeds):
        raise ValueError("components_list length must match embeds length.")
    all_attachments: list[tuple[str, bytes, str]] = []
    if attachment is not None:
        all_attachments.append(attachment)
    if attachments:
        all_attachments.extend(attachments)
    files_payload = {f"files[{i}]": att for i, att in enumerate(all_attachments)} if all_attachments else None

    step = max(1, min(2, batch_size))
    url = f"https://discord.com/api/v10/channels/{channel_id}/messages"
    headers = {"Authorization": f"Bot {bot_token}"}

    owns_client = client is None
    http = client or httpx.AsyncClient()
    sent = 0
    try:
        if components_list is not None:
            for idx, (embed, components) in enumerate(zip(embeds, components_list)):
                body: dict[str, Any] = {"embeds": [embed], "components": components}
                if files_payload is not None and idx == 0:
                    await _post_discord_with_retry(
                        http,
                        url,
                        headers,
                        data={"payload_json": json.dumps(body)},
                        files=files_payload,
                    )
                else:
                    await _post_discord_with_retry(http, url, headers, body)
                sent += 1
                if idx + 1 < len(embeds) and delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
        else:
            batches = [embeds[i : i + step] for i in range(0, len(embeds), step)]
            for idx, batch in enumerate(batches):
                body = {"embeds": batch}
                if files_payload is not None and idx == 0:
                    await _post_discord_with_retry(
                        http,
                        url,
                        headers,
                        data={"payload_json": json.dumps(body)},
                        files=files_payload,
                    )
                else:
                    await _post_discord_with_retry(http, url, headers, body)
                sent += len(batch)
                if idx + 1 < len(batches) and delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
    finally:
        if owns_client:
            await http.aclose()
    return sent


async def send_discord_text(
    bot_token: str,
    channel_id: str,
    content: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Send a compact text alert message to Discord with 429 Retry-After handling."""
    url = f"https://discord.com/api/v10/channels/{channel_id}/messages"
    headers = {"Authorization": f"Bot {bot_token}"}
    owns_client = client is None
    http = client or httpx.AsyncClient()
    try:
        await _post_discord_with_retry(http, url, headers, {"content": content[:2000]})
    finally:
        if owns_client:
            await http.aclose()
