"""OpenAI-compatible chat-completions adapter."""

import os
from typing import Any


class LLMClient:
    """Thin wrapper around the OpenAI SDK, compatible with custom injected clients."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 client: Any | None = None) -> None:
        if client is not None:
            self.client = client
            self.owned = False
            return
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install hermes-lite with its OpenAI dependency") from exc
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.owned = True

    def complete(self, *, model: str, messages: list[dict[str, Any]],
                 tools: list[dict[str, Any]] | None = None) -> Any:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return self.client.chat.completions.create(**kwargs)

    def close(self) -> None:
        if self.owned and hasattr(self.client, "close"):
            self.client.close()