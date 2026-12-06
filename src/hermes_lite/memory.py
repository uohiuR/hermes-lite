"""Bounded, file-backed memory with frozen per-session snapshots."""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENTRY_DELIMITER = "\n§\n"
MEMORY_LIMIT = 2200
USER_LIMIT = 1375


@dataclass(frozen=True)
class MemorySnapshot:
    memory: str
    user: str


class MemoryStore:
    """Store curated memory entries in ``memories/MEMORY.md`` and ``USER.md``."""

    def __init__(self, home: str | Path, memory_limit: int = MEMORY_LIMIT,
                 user_limit: int = USER_LIMIT) -> None:
        self.directory = Path(home).expanduser() / "memories"
        self.limits = {"memory": memory_limit, "user": user_limit}
        self.paths = {"memory": self.directory / "MEMORY.md", "user": self.directory / "USER.md"}
        self._lock = threading.RLock()

    def _read_entries(self, target: str) -> list[str]:
        path = self.paths[target]
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
        return [entry for entry in text.split(ENTRY_DELIMITER) if entry.strip()]

    def _write_entries(self, target: str, entries: list[str]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.paths[target].write_text(ENTRY_DELIMITER.join(entries), encoding="utf-8")

    def snapshot(self) -> MemorySnapshot:
        """Read both memory files once; callers retain this immutable prompt snapshot."""
        with self._lock:
            return MemorySnapshot("\n".join(self._read_entries("memory")),
                                  "\n".join(self._read_entries("user")))

    def list(self, target: str = "memory") -> list[str]:
        target = self._target(target)
        with self._lock:
            return list(self._read_entries(target))

    def apply(self, target: str = "memory", action: str | None = None,
              content: str | None = None, old_text: str | None = None,
              new_text: str | None = None,
              operations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Apply one or more add/patch/remove operations atomically against the size limit."""
        try:
            target = self._target(target)
            with self._lock:
                entries = self._read_entries(target)
                working = list(entries)
                ops = operations if operations is not None else [{"action": action, "content": content or new_text,
                                                                   "old_text": old_text}]
                if not ops or any(not isinstance(op, dict) for op in ops):
                    return {"success": False, "error": "Expected an action or a list of operation objects."}
                for operation in ops:
                    error = self._apply_one(working, operation)
                    if error:
                        return {"success": False, "error": error}
                size = len(ENTRY_DELIMITER.join(working))
                if size > self.limits[target]:
                    return {"success": False, "error": f"{target} memory limit is {self.limits[target]} characters; result is {size}."}
                self._write_entries(target, working)
            return {"success": True, "target": target, "entries": len(working), "characters": size}
        except (OSError, UnicodeError, ValueError) as exc:
            return {"success": False, "error": f"Memory I/O failed: {exc}"}

    @staticmethod
    def _apply_one(entries: list[str], operation: dict[str, Any]) -> str | None:
        action = operation.get("action")
        content = operation.get("content") or operation.get("new_text")
        old_text = operation.get("old_text")
        if action == "add":
            if not isinstance(content, str) or not content.strip():
                return "add requires non-empty content."
            entries.append(content.strip())
            return None
        if action not in {"patch", "remove"}:
            return "Action must be add, patch, or remove."
        if not isinstance(old_text, str) or not old_text:
            return f"{action} requires old_text."
        matches = [index for index, entry in enumerate(entries) if old_text in entry]
        if len(matches) != 1:
            return "old_text must match exactly one memory entry."
        index = matches[0]
        if action == "remove":
            entries.pop(index)
            return None
        if not isinstance(content, str) or not content.strip():
            return "patch requires non-empty content."
        entries[index] = entries[index].replace(old_text, content.strip(), 1)
        return None

    @staticmethod
    def _target(target: str) -> str:
        if target not in {"memory", "user"}:
            raise ValueError("target must be 'memory' or 'user'")
        return target