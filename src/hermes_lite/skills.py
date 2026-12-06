"""Skill discovery, progressive reading, and safe skill-file management."""

import json
import logging
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

from hermes_lite._compat import UTC

logger = logging.getLogger(__name__)


class SkillLibrary:
    """Index skills from the agent home and additional read/write skill roots."""

    def __init__(self, home: str | Path, extra_dirs: list[str | Path] | None = None) -> None:
        self.home_root = Path(home).expanduser() / "skills"
        self.roots = [self.home_root, *(Path(item).expanduser() for item in extra_dirs or [])]
        self.home_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def index(self) -> list[dict[str, str]]:
        with self._lock:
            items: dict[str, dict[str, str]] = {}
            for root in self.roots:
                if not root.exists():
                    continue
                for skill_file in root.rglob("SKILL.md"):
                    if not skill_file.is_file() or ".archive" in skill_file.relative_to(root).parts:
                        continue
                    metadata, _ = self._parse(skill_file.read_text(encoding="utf-8"))
                    name = str(metadata.get("name") or skill_file.parent.name)
                    items.setdefault(name, {"name": name, "description": str(metadata.get("description", ""))})
            return sorted(items.values(), key=lambda item: item["name"].casefold())

    def view(self, name: str, file_path: str | None = None) -> dict[str, Any]:
        with self._lock:
            directory = self._find(name)
            relative = self._relative(file_path or "SKILL.md")
            path = self._contained(directory, relative.as_posix())
            if not path.is_file():
                return {"success": False, "error": f"Skill file not found: {relative}"}
            content = path.read_text(encoding="utf-8")
            self._record_usage(directory, view=True)
            return {"success": True, "name": name, "file_path": relative.as_posix(), "content": content}

    def manage(self, action: str, name: str, content: str | None = None,
               file_path: str = "SKILL.md", old_text: str | None = None,
               new_text: str | None = None) -> dict[str, Any]:
        try:
            with self._lock:
                if action == "create":
                    return self._create(name, content)
                if action == "restore":
                    return self.restore(name)
                if action == "archive":
                    return self.archive(name)
                directory = self._find(name)
                if action == "delete":
                    shutil.rmtree(directory)
                    return {"success": True, "action": action, "name": name}
                if action in {"pin", "unpin"}:
                    if not self._is_home_skill(directory):
                        return {"success": False, "error": "Only home-managed skills can be pinned."}
                    usage = self._read_usage(directory)
                    usage["pinned"] = action == "pin"
                    self._write_usage(directory, usage)
                    return {"success": True, "action": action, "name": name}
                relative = self._relative(file_path)
                path = self._contained(directory, relative.as_posix())
                if action == "write_file":
                    if not isinstance(content, str):
                        return {"success": False, "error": "write_file requires content."}
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")
                elif action == "patch":
                    if not path.is_file() or not old_text:
                        return {"success": False, "error": "patch requires an existing file and old_text."}
                    text = path.read_text(encoding="utf-8")
                    if text.count(old_text) != 1:
                        return {"success": False, "error": "old_text must match exactly once."}
                    path.write_text(text.replace(old_text, new_text or "", 1), encoding="utf-8")
                elif action == "remove_file":
                    path.unlink()
                else:
                    return {"success": False, "error": "Unknown skill action."}
                self._record_usage(directory, patch=True)
                return {"success": True, "action": action, "name": name, "file_path": relative.as_posix()}
        except (OSError, ValueError, UnicodeError) as exc:
            return {"success": False, "error": str(exc)}

    def _create(self, name: str, content: str | None) -> dict[str, Any]:
        relative = self._relative(name)
        if len(relative.parts) != 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", relative.name):
            return {"success": False, "error": "Skill name must be a simple directory name."}
        directory = self._contained(self.home_root, relative.as_posix())
        if directory.exists():
            return {"success": False, "error": f"Skill already exists: {name}"}
        directory.mkdir(parents=True)
        default = f"---\nname: {name}\ndescription: User-created skill\n---\n\n"
        (directory / "SKILL.md").write_text(content if content is not None else default, encoding="utf-8")
        self._write_usage(directory, self._default_usage(directory))
        return {"success": True, "action": "create", "name": name}

    def _find(self, name: str) -> Path:
        relative = self._relative(name)
        for root in self.roots:
            candidate = self._contained(root, relative.as_posix())
            if (candidate / "SKILL.md").is_file():
                return candidate
            if not root.exists():
                continue
            for skill_file in root.rglob("SKILL.md"):
                if ".archive" in skill_file.relative_to(root).parts:
                    continue
                try:
                    safe_file = self._contained(root, skill_file.relative_to(root).as_posix())
                    metadata, _ = self._parse(safe_file.read_text(encoding="utf-8"))
                except (OSError, ValueError, UnicodeError):
                    continue
                if metadata.get("name") == name:
                    return safe_file.parent
        raise ValueError(f"Skill not found: {name}")

    def record_skill_use(self, name: str, when: datetime | str | None = None) -> None:
        """Record a successful skill use independently of whether it was just viewed."""
        with self._lock:
            directory = self._find(name)
            if not self._is_home_skill(directory):
                return
            usage = self._read_usage(directory)
            usage["view_count"] = int(usage.get("view_count", 0)) + 1
            usage["last_used"] = _iso_timestamp(when)
            if usage.get("state") == "stale":
                usage["state"] = "active"
            self._write_usage(directory, usage)

    def usage_for(self, name: str) -> dict[str, Any]:
        with self._lock:
            return self._read_usage(self._find(name))

    def usage_records(self) -> list[dict[str, Any]]:
        records = []
        with self._lock:
            for skill_file in self.home_root.rglob("SKILL.md"):
                relative = skill_file.relative_to(self.home_root)
                if ".archive" in relative.parts or not skill_file.is_file():
                    continue
                metadata, _ = self._parse(skill_file.read_text(encoding="utf-8"))
                records.append({"name": str(metadata.get("name") or skill_file.parent.name),
                                "path": skill_file.parent, "usage": self._read_usage(skill_file.parent)})
        return records

    def set_state(self, name: str, state: str) -> None:
        with self._lock:
            directory = self._find(name)
            usage = self._read_usage(directory)
            usage["state"] = state
            self._write_usage(directory, usage)

    def archive(self, name: str) -> dict[str, Any]:
        with self._lock:
            directory = self._find(name)
            root = self.home_root.resolve()
            if directory.resolve() == root or root not in directory.resolve().parents:
                return {"success": False, "error": "Only skills in the agent home can be archived."}
            archive_root = self.home_root / ".archive"
            archive_root.mkdir(parents=True, exist_ok=True)
            destination = archive_root / directory.name
            if destination.exists():
                return {"success": False, "error": f"Archived skill already exists: {name}"}
            usage = self._read_usage(directory)
            usage["archived_state"] = usage.get("state", "active")
            usage["state"] = "archived"
            self._write_usage(directory, usage)
            shutil.move(str(directory), str(destination))
            return {"success": True, "action": "archive", "name": name}

    def restore(self, name: str) -> dict[str, Any]:
        with self._lock:
            relative = self._relative(name)
            archive_root = self._contained(self.home_root, ".archive")
            directory = self._contained(archive_root, relative.as_posix())
            if not (directory / "SKILL.md").is_file():
                return {"success": False, "error": f"Archived skill not found: {name}"}
            destination = self._contained(self.home_root, relative.as_posix())
            if destination.exists():
                return {"success": False, "error": f"Skill already exists: {name}"}
            usage = self._read_usage(directory)
            usage["state"] = usage.pop("archived_state", "stale")
            self._write_usage(directory, usage)
            shutil.move(str(directory), str(destination))
            return {"success": True, "action": "restore", "name": name}

    def file_exists(self, name: str, file_path: str = "SKILL.md") -> bool:
        with self._lock:
            return self._contained(self._find(name), self._relative(file_path).as_posix()).is_file()

    def _record_usage(self, directory: Path, *, view: bool = False, patch: bool = False) -> None:
        if not self._is_home_skill(directory):
            return
        usage = self._read_usage(directory)
        if view:
            usage["view_count"] = int(usage.get("view_count", 0)) + 1
        if patch:
            usage["patch_count"] = int(usage.get("patch_count", 0)) + 1
        usage["last_used"] = _iso_timestamp(None)
        if usage.get("state") == "stale":
            usage["state"] = "active"
        try:
            self._write_usage(directory, usage)
        except OSError as exc:
            logger.warning("Could not record usage for skill %s: %s", directory.name, exc)

    def _is_home_skill(self, directory: Path) -> bool:
        root = self.home_root.resolve()
        candidate = directory.resolve()
        return candidate == root or root in candidate.parents

    def _default_usage(self, directory: Path) -> dict[str, Any]:
        created = datetime.fromtimestamp((directory / "SKILL.md").stat().st_mtime, UTC).isoformat()
        return {"view_count": 0, "last_used": created, "created_at": created,
                "patch_count": 0, "state": "active", "pinned": False}

    def _read_usage(self, directory: Path) -> dict[str, Any]:
        path = directory / ".usage.json"
        if not path.is_file():
            return self._default_usage(directory)
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return {**self._default_usage(directory), **value}
        except (OSError, UnicodeError, json.JSONDecodeError):
            logger.warning("Ignoring invalid skill usage metadata: %s", path)
        return self._default_usage(directory)

    @staticmethod
    def _write_usage(directory: Path, usage: dict[str, Any]) -> None:
        (directory / ".usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _relative(value: str) -> Path:
        win = PureWindowsPath(value)
        posix = PurePosixPath(value)
        if (not value or "\\" in value or posix.is_absolute() or win.is_absolute() or win.drive
                or ".." in posix.parts or ".." in win.parts or ".archive" in posix.parts
                or ".usage.json" in posix.parts):
            raise ValueError("Skill path must be relative, non-reserved, and cannot contain traversal components.")
        return Path(*posix.parts)

    @staticmethod
    def _contained(root: Path, relative: str) -> Path:
        root_resolved = root.resolve()
        candidate = (root / relative).resolve()
        if candidate != root_resolved and root_resolved not in candidate.parents:
            raise ValueError("Skill path escapes its skill directory.")
        return candidate

    @staticmethod
    def _parse(text: str) -> tuple[dict[str, Any], str]:
        if not text.startswith("---\n"):
            return {}, text
        frontmatter, separator, remainder = text[4:].partition("\n---")
        if not separator:
            return {}, text
        try:
            metadata = yaml.safe_load(frontmatter)
        except yaml.YAMLError:
            return {}, text
        body = remainder.split("\n", 1)[1] if "\n" in remainder else ""
        return (metadata if isinstance(metadata, dict) else {}), body.lstrip("\n")


def _iso_timestamp(value: datetime | str | None) -> str:
    if value is None:
        value = datetime.now(UTC)
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat()