"""Context size estimation and pair-safe conversation compression."""

import json
from collections.abc import Callable
from typing import Any


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative, dependency-free token estimate suitable for a trigger threshold."""
    return max(1, sum(len(json.dumps(message, ensure_ascii=False, default=str)) for message in messages) // 4)


def _tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    value = message.get("tool_calls") or []
    return [dict(call) if isinstance(call, dict) else call.model_dump() for call in value]


def _groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(messages):
        group = [messages[index]]
        calls = _tool_calls(messages[index])
        if calls:
            expected = {call.get("id") for call in calls}
            found: set[str] = set()
            cursor = index + 1
            while cursor < len(messages) and messages[cursor].get("role") == "tool":
                group.append(messages[cursor])
                found.add(str(messages[cursor].get("tool_call_id")))
                cursor += 1
                if expected <= found:
                    break
            index = cursor
        else:
            index += 1
        groups.append(group)
    return groups


def compress_messages(messages: list[dict[str, Any]], summarize: Callable[[str], str],
                      threshold: int, keep_recent: int = 4) -> list[dict[str, Any]]:
    """Summarize old whole turns while never separating a tool call from its result."""
    if estimate_tokens(messages) <= threshold:
        return list(messages)
    prefix = messages[:1] if messages and messages[0].get("role") == "system" else []
    conversation = messages[len(prefix):]
    groups = _groups(conversation)
    keep_first = groups[:1]
    recent = groups[1:][-keep_recent:] if keep_recent else []
    middle_end = len(groups) - len(recent)
    middle = groups[len(keep_first):middle_end]
    if not middle:
        return list(messages)
    old_text = json.dumps([message for group in middle for message in group], ensure_ascii=False, default=str)
    summary = summarize(old_text).strip()
    if not summary:
        return list(messages)
    summary_message = {"role": "user", "content": "Earlier conversation summary (for continuity):\n" + summary}
    return prefix + [message for group in keep_first for message in group] + [summary_message] + [
        message for group in recent for message in group]