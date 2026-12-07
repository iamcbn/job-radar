from typing import Any

import httpx


def send_discord_message(
    bot_token: str,
    channel_id: str,
    content: str = "",
    embeds: list[dict[str, Any]] | None = None,
) -> None:
    url = f"https://discord.com/api/v10/channels/{channel_id}/messages"
    headers = {"Authorization": f"Bot {bot_token}"}
    payload: dict[str, Any] = {}
    if content:
        payload["content"] = content[:2000]
    if embeds:
        payload["embeds"] = embeds
    response = httpx.post(url, headers=headers, json=payload, timeout=10.0)
    response.raise_for_status()
