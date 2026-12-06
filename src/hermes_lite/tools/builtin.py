"""Built-in memory, skill, todo, and opt-in file/terminal toolsets."""

import json
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from hermes_lite.memory import MemoryStore
from hermes_lite.session_store import SessionStore
from hermes_lite.skills import SkillLibrary
from hermes_lite.tools.registry import Tool, ToolRegistry, tool
from hermes_lite.tools.session_search import register_session_search


def build_builtin_tools(registry: ToolRegistry, toolsets: list[str], home: Path,
                        memory: MemoryStore, skills: SkillLibrary,
                        session_store: SessionStore | None = None,
                        current_session_id: Any | None = None,
                        require_skill_read_before_write: bool = False) -> Callable[[], None] | None:
    """Register only explicitly selected toolsets; file and terminal are opt-in."""
    reset_skill_guard = None
    if "memory" in toolsets:
        _register_memory(registry, memory)
    if "skills" in toolsets:
        reset_skill_guard = _register_skills(registry, skills, require_skill_read_before_write)
    if "todo" in toolsets:
        _register_todo(registry, home)
    if "file" in toolsets:
        _register_files(registry, home)
    if "terminal" in toolsets:
        _register_terminal(registry, home)
    if "session_search" in toolsets and session_store is not None and current_session_id is not None:
        register_session_search(registry, session_store, current_session_id)
    return reset_skill_guard


def _register_memory(registry: ToolRegistry, store: MemoryStore) -> None:
    def memory(action: Literal["add", "patch", "remove"] | None = None,
               target: Literal["memory", "user"] = "memory", content: str | None = None,
               old_text: str | None = None, new_text: str | None = None,
               operations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Add, patch, or remove curated memory entries, alone or in a batch.

        Args:
            action: Single operation, or omit when using operations.
            target: Select the personal memory or user profile file.
            content: Entry text for add or replacement text for patch.
            old_text: Unique existing text to patch or remove.
            new_text: Alias for content.
            operations: Atomic list of {action, content?, old_text?} operations.
        """
        return store.apply(target, action, content, old_text, new_text, operations)
    schema = {
        "type": "object",
        "properties": {
            "target": {"type": "string", "enum": ["memory", "user"],
                       "description": "Which memory store: 'memory' for personal notes, 'user' for user profile."},
            "operations": {
                "type": "array",
                "description": "Changes applied atomically in one call against the final char budget; a single change is a one-item list.",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["add", "patch", "remove"]},
                        "content": {"type": "string", "description": "Required for add and patch; for patch this replaces old_text."},
                        "old_text": {"type": "string", "description": "Required for patch and remove; text from one existing entry."},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["target", "operations"],
    }
    description = (
        "Save durable facts to persistent memory that survive across sessions. Memory is injected into every future turn, "
        "so keep entries compact and high-signal.\n\n"
        "HOW: make all changes to one target in one call via operations; the batch applies atomically and the character "
        "limit is checked against the final result.\n\n"
        "TARGETS: 'user' is for who the user is; 'memory' is for environment, conventions, and durable notes. "
        "Task-specific procedures and preferences belong in skills, not global memory."
    )
    registry.register(Tool("memory", description, schema, memory))


def _register_skills(registry: ToolRegistry, library: SkillLibrary,
                     require_read_before_write: bool = False) -> Callable[[], None]:
    viewed_files: set[tuple[str, str]] = set()

    @tool
    def skills_list() -> list[dict[str, str]]:
        """List available skills by name and short description."""
        return library.index()

    @tool
    def skill_view(name: str, file_path: str | None = None) -> dict[str, Any]:
        """Read a skill's instructions or one file inside its skill directory.

        Args:
            name: Skill name or relative skill directory.
            file_path: Optional relative path, such as references/example.md.
        """
        result = library.view(name, file_path)
        if result.get("success"):
            viewed_files.add((name, file_path or "SKILL.md"))
        return result

    @tool
    def skill_manage(action: Literal["create", "patch", "write_file", "remove_file", "delete",
                                    "archive", "restore", "pin", "unpin"],
                     name: str, content: str | None = None, file_path: str = "SKILL.md",
                     old_text: str | None = None, new_text: str | None = None) -> dict[str, Any]:
        """Create, patch, add/remove a skill file, archive, restore, or pin a skill.

        Args:
            action: The requested skill operation.
            name: Skill directory name.
            content: Full content for create/write_file.
            file_path: Relative path within the selected skill.
            old_text: Unique text to replace when patching.
            new_text: Replacement text when patching.
        """
        if require_read_before_write:
            if action == "delete":
                return {"success": False, "error": "Skill deletion is disabled during review."}
            guarded_path = "SKILL.md" if action == "delete" else file_path
            try:
                existing = action in {"patch", "remove_file", "delete"} or (
                    action == "write_file" and library.file_exists(name, guarded_path))
                if existing and (name, guarded_path) not in viewed_files:
                    return {"success": False,
                            "error": "Read-before-write required: call skill_view for this exact file first."}
            except ValueError as exc:
                return {"success": False, "error": str(exc)}
        return library.manage(action, name, content, file_path, old_text, new_text)
    registry.register(skills_list)
    registry.register(skill_view)
    registry.register(skill_manage)

    def reset_viewed_files() -> None:
        viewed_files.clear()

    return reset_viewed_files


def _register_todo(registry: ToolRegistry, home: Path) -> None:
    path = home / "todos.json"
    lock = threading.RLock()

    @tool
    def todo(action: Literal["list", "add", "complete", "remove"],
             text: str | None = None, todo_id: str | None = None) -> dict[str, Any]:
        """Maintain a small persistent todo list.

        Args:
            action: List, add, complete, or remove an item.
            text: Task description required by add.
            todo_id: Item identifier required by complete or remove.
        """
        with lock:
            items = _read_json_list(path)
            if action == "list":
                return {"success": True, "todos": items}
            if action == "add":
                if not text or not text.strip():
                    return {"success": False, "error": "add requires text."}
                item = {"id": str(max((int(row["id"]) for row in items), default=0) + 1),
                        "text": text.strip(), "done": False}
                items.append(item)
            else:
                selected = next((row for row in items if row["id"] == str(todo_id)), None)
                if selected is None:
                    return {"success": False, "error": "todo_id was not found."}
                if action == "complete":
                    selected["done"] = True
                elif action == "remove":
                    items.remove(selected)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            return {"success": True, "todos": items}
    registry.register(todo)


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("Todo file must contain a JSON list.")
    return value


def _register_files(registry: ToolRegistry, home: Path) -> None:
    root = home.resolve()

    def safe_path(path: str) -> Path:
        candidate = (root / path).resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError("File path must stay inside the agent home directory.")
        return candidate

    @tool
    def read_file(path: str) -> str:
        """Read a UTF-8 file inside the agent home directory."""
        return safe_path(path).read_text(encoding="utf-8")

    @tool
    def write_file(path: str, content: str) -> dict[str, Any]:
        """Write a UTF-8 file inside the agent home directory."""
        target = safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"success": True, "path": str(target.relative_to(root))}

    @tool(name="patch")
    def patch_file(path: str, old_text: str, new_text: str) -> dict[str, Any]:
        """Replace one unique text occurrence in a file inside the agent home directory."""
        target = safe_path(path)
        text = target.read_text(encoding="utf-8")
        if text.count(old_text) != 1:
            return {"success": False, "error": "old_text must match exactly once."}
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return {"success": True}

    @tool
    def search_files(query: str, glob: str = "**/*") -> list[dict[str, str]]:
        """Search text files under the agent home directory."""
        matches = []
        for path in root.glob(glob):
            resolved = path.resolve()
            if (resolved != root and root not in resolved.parents) or not resolved.is_file():
                continue
            if resolved.stat().st_size > 1_000_000:
                continue
            try:
                for line_number, line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), 1):
                    if query in line:
                        matches.append({"path": str(resolved.relative_to(root)), "line": str(line_number), "text": line})
            except (OSError, UnicodeError):
                continue
        return matches[:100]

    registry.register(read_file)
    registry.register(write_file)
    registry.register(patch_file)
    registry.register(search_files)


def _register_terminal(registry: ToolRegistry, home: Path) -> None:
    @tool
    def terminal(command: str, timeout: int = 30) -> dict[str, Any]:
        """Run a shell command in the agent home directory (opt-in toolset)."""
        result = subprocess.run(command, cwd=home, shell=True, text=True, capture_output=True,
                               timeout=min(max(timeout, 1), 120), check=False)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    registry.register(terminal)