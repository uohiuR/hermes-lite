"""Read-only conversation-history search and browsing tool."""

from collections.abc import Callable
from typing import Any

from hermes_lite.session_store import SessionStore
from hermes_lite.tools.registry import ToolRegistry, tool


def register_session_search(registry: ToolRegistry, store: SessionStore,
                            current_session_id: Callable[[], str | None]) -> None:
    """Register a tool for searching and reading stored conversations."""
    @tool
    def session_search(query: str | None = None, session_id: str | None = None,
                       around_message_id: int | None = None, limit: int = 10) -> dict[str, Any]:
        """Search prior conversations, read one transcript, scroll around a message, or browse recent sessions.

        Args:
            query: Search phrase for discovery; the current conversation is excluded.
            session_id: Read a selected transcript, or browse when omitted.
            around_message_id: Scroll context around a message id in the selected session.
            limit: Maximum search hits or recent sessions to return.
        """
        if session_id:
            if around_message_id is not None:
                return {"mode": "scroll", "messages": store.scroll(session_id, around_message_id)}
            transcript = store.read_session(session_id)
            return {"mode": "read", "transcript": transcript}
        if around_message_id is not None:
            return {"success": False, "error": "around_message_id requires session_id."}
        excluded = current_session_id()
        if query:
            return {"mode": "search", "results": store.search(query, excluded, limit)}
        return {"mode": "browse", "sessions": store.recent_sessions(limit, excluded)}

    registry.register(session_search)