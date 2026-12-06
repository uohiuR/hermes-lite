"""Bounded parallel task delegation tool registration."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from hermes_lite.tools.registry import ToolRegistry, tool


def register_delegation_tool(registry: ToolRegistry,
                             run_task: Callable[[dict[str, Any]], dict[str, Any]],
                             max_concurrent: int = 3) -> None:
    """Register a tool that runs independent tasks in isolated child agents."""
    @tool
    def delegate_task(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Delegate independent subtasks to parallel child agents and collect their results.

        Args:
            tasks: Tasks with required goal and optional context/toolsets.
        """
        if not tasks:
            return []
        if len(tasks) > max_concurrent:
            return [{"status": "failed", "error": f"At most {max_concurrent} subagents may run per delegation."}]
        results: list[dict[str, Any] | None] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=max_concurrent, thread_name_prefix="hermes-lite-child") as executor:
            futures = {executor.submit(run_task, task): index for index, task in enumerate(tasks)}
            for future in as_completed(futures):
                index = futures[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    results[index] = {"status": "failed", "error": str(exc)}
        return [item or {"status": "failed", "error": "Subagent returned no result."} for item in results]

    registry.register(delegate_task)