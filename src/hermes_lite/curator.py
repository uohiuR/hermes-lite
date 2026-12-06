"""Usage-aware skill staleness and archive management."""

import json
import logging
import threading
from datetime import datetime, timedelta
from typing import Any, Callable

from hermes_lite._compat import UTC
from hermes_lite.skills import SkillLibrary

logger = logging.getLogger(__name__)


class Curator:
    """Mark unused skills stale and archive old, unpinned skills without deleting them."""

    def __init__(self, skills: SkillLibrary, stale_after_days: int = 90,
                 archive_after_days: int = 180, interval_seconds: int = 86_400,
                 consolidate: Callable[[list[dict[str, Any]]], Any] | None = None) -> None:
        if stale_after_days < 1 or archive_after_days <= stale_after_days or interval_seconds < 1:
            raise ValueError("Curator ages and interval must be positive, with archive age after stale age.")
        self.skills = skills
        self.stale_after = timedelta(days=stale_after_days)
        self.archive_after = timedelta(days=archive_after_days)
        self.interval_seconds = interval_seconds
        self.consolidate = consolidate
        self.state_path = skills.home_root / ".curator_state"
        self._lock = threading.RLock()

    def run(self, now: datetime | None = None) -> dict[str, Any]:
        current = _as_utc(now or datetime.now(UTC))
        report: dict[str, Any] = {"stale": [], "archived": [], "pinned": [], "errors": []}
        with self._lock:
            for record in self.skills.usage_records():
                usage = record["usage"]
                name = record["name"]
                if usage.get("pinned"):
                    report["pinned"].append(name)
                    continue
                try:
                    last_used = _as_utc(usage.get("last_used") or usage.get("created_at"))
                except (TypeError, ValueError):
                    report["errors"].append({"name": name, "error": "Invalid skill usage timestamp."})
                    continue
                age = max(timedelta(0), current - last_used)
                if age >= self.archive_after:
                    try:
                        result = self.skills.archive(name)
                    except (OSError, ValueError) as exc:
                        report["errors"].append({"name": name, "error": str(exc)})
                        continue
                    if result.get("success"):
                        report["archived"].append(name)
                    else:
                        report["errors"].append({"name": name, "error": result.get("error")})
                elif age >= self.stale_after and usage.get("state") != "stale":
                    self.skills.set_state(name, "stale")
                    report["stale"].append(name)
            if self.consolidate is not None:
                try:
                    self.consolidate(self.skills.usage_records())
                except Exception as exc:
                    logger.exception("Skill consolidation failed")
                    report["errors"].append({"name": "consolidation", "error": str(exc)})
            self._write_state(current, report)
        return report

    def maybe_run(self, now: datetime | None = None) -> dict[str, Any] | None:
        current = _as_utc(now or datetime.now(UTC))
        with self._lock:
            last_run = self._last_run()
            if last_run is not None and current - last_run < timedelta(seconds=self.interval_seconds):
                return None
            return self.run(current)

    def _last_run(self) -> datetime | None:
        if not self.state_path.is_file():
            return None
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
            return _as_utc(value.get("last_run")) if isinstance(value, dict) else None
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            logger.warning("Ignoring invalid curator state file: %s", self.state_path)
            return None

    def _write_state(self, now: datetime, report: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps({"last_run": now.isoformat(), "report": report},
                                              ensure_ascii=False, indent=2), encoding="utf-8")


def _as_utc(value: datetime | str | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)