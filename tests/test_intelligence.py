import json
import threading
from datetime import datetime, timedelta
from types import SimpleNamespace

from hermes_lite import Agent
from hermes_lite.curator import Curator
from hermes_lite._compat import UTC
from hermes_lite.memory import MemoryStore
from hermes_lite.review import ReviewRunner
from hermes_lite.session_store import SessionStore
from hermes_lite.skills import SkillLibrary


def response(content=None, calls=None):
    function_calls = [SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
                      for call_id, name, arguments in calls or []]
    message = SimpleNamespace(content=content, tool_calls=function_calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class DelegatingClient:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        messages = kwargs["messages"]
        user_message = next(item["content"] for item in reversed(messages) if item["role"] == "user")
        with self.lock:
            self.calls.append(kwargs)
        if user_message.startswith("Goal: "):
            goal = user_message.splitlines()[0][len("Goal: "):]
            return response(f"completed {goal}")
        if any(item.get("tool_calls") for item in messages):
            return response("delegation complete")
        tasks = [
            {"goal": "summarize alpha", "context": "source A"},
            {"goal": "summarize beta", "context": "source B"},
        ]
        return response(calls=[("delegate", "delegate_task", json.dumps({"tasks": tasks}))])


def test_session_store_search_read_scroll_and_exclusion(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    previous = store.create_session(title="Previous", model="test-model")
    first_id = store.append_message(previous, "user", "Find the durable project convention")
    middle_id = store.append_message(previous, "assistant", "Use SQLite for session history")
    last_id = store.append_message(previous, "user", "Keep searches isolated")
    store.end_session(previous)
    current = store.create_session(title="Current", model="test-model")
    store.append_message(current, "user", "The current secret phrase")

    hits = store.search("durable project convention", exclude_session_id=current)
    transcript = store.read_session(previous)
    around = store.scroll(previous, middle_id, before=1, after=1)
    visible = store.search("current secret phrase", exclude_session_id=current)
    store._fts_enabled = False
    fallback_hits = store.search("durable project convention", exclude_session_id=current)

    assert hits and hits[0]["session_id"] == previous
    assert len(transcript["messages"]) == 3
    assert [message["id"] for message in around] == [first_id, middle_id, last_id]
    assert visible == []
    assert fallback_hits and fallback_hits[0]["session_id"] == previous


def test_agent_session_search_persistence_and_reset(tmp_path):
    responses = iter([response("first answer"), response("second answer")])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: next(responses))))
    agent = Agent(home=tmp_path, toolsets=["session_search"], client=client, curator=False)
    prior = agent.session_store.create_session(title="Earlier research", model="test-model")
    agent.session_store.append_message(prior, "user", "A previous durable sentence")
    first_session = agent.session_id

    assert agent.chat("Current independent question") == "first answer"
    persisted = agent.session_store.read_session(first_session)
    search = json.loads(agent.registry.call("session_search", {"query": "previous durable sentence"}))
    browse = json.loads(agent.registry.call("session_search", {}))
    agent.reset()

    assert [item["role"] for item in persisted["messages"]] == ["user", "assistant"]
    assert search["results"][0]["session_id"] == prior
    assert first_session not in {item["id"] for item in browse["sessions"]}
    assert agent.session_store.read_session(first_session)["session"]["ended_at"] is not None
    assert agent.session_id != first_session
    assert agent.chat("New session question") == "second answer"
    agent.close()


def test_agent_persists_parallel_child_sessions_without_recursive_delegation(tmp_path):
    client = DelegatingClient()
    agent = Agent(home=tmp_path, client=client, curator=False, max_subagents=2)
    try:
        result = agent.run("Coordinate two research tasks")
        tool_result = json.loads(next(item["content"] for item in result.messages if item.get("name") == "delegate_task"))
        store = SessionStore(tmp_path / "sessions.sqlite3")
        sessions = store.recent_sessions(limit=10)
        children = [session for session in sessions if session["parent_id"] == agent.session_id]

        assert result.content == "delegation complete"
        assert [item["status"] for item in tool_result] == ["completed", "completed"]
        assert len(children) == 2
        assert all("delegate_task" not in {
            schema["function"]["name"] for schema in call["tools"]
        } for call in client.calls if any(message["content"].startswith("Goal: ")
                                           for message in call["messages"] if message.get("role") == "user"))
    finally:
        agent.close()


def test_review_routes_memory_and_requires_fresh_skill_read(tmp_path):
    library = SkillLibrary(tmp_path)
    library.manage("create", "research", "---\nname: research\ndescription: Research\n---\n\nCheck sources.")
    memory = MemoryStore(tmp_path)
    runner = ReviewRunner(lambda **_: None, "test-model", tmp_path,
                          memory, library, toolsets=["memory", "skills"])

    rejected = json.loads(runner.registry.call("skill_manage", {
        "action": "patch", "name": "research", "old_text": "Check sources.", "new_text": "Verify sources."}))
    viewed = json.loads(runner.registry.call("skill_view", {"name": "research"}))
    accepted = json.loads(runner.registry.call("skill_manage", {
        "action": "patch", "name": "research", "old_text": "Check sources.", "new_text": "Verify sources."}))
    prompt = runner.prompt

    assert rejected["success"] is False
    assert "read-before-write" in rejected["error"].lower()
    assert viewed["success"] is True
    assert accepted["success"] is True
    assert "USER.md" in prompt and "MEMORY.md" in prompt
    assert memory.snapshot().memory == ""
    assert library.usage_for("research")["patch_count"] == 1


def test_long_review_transcript_is_digested_before_review(tmp_path):
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        return response("Digest of durable findings" if kwargs.get("tools") is None else "Reviewed")

    runner = ReviewRunner(complete, "test-model", tmp_path, MemoryStore(tmp_path),
                          SkillLibrary(tmp_path), toolsets=[], max_transcript_chars=40)
    runner.review([{"role": "user", "content": "long untrusted transcript " * 20}])

    assert runner.registry.schemas() == []
    assert "No memory or skill tools" in runner.prompt
    assert len(calls) == 2
    assert calls[0]["tools"] is None
    assert "Digest of durable findings" in calls[1]["messages"][1]["content"]


def test_review_read_guard_is_scoped_to_one_review(tmp_path):
    library = SkillLibrary(tmp_path)
    library.manage("create", "research", "---\nname: research\ndescription: Research\n---\n\nCheck sources.")
    scripted = iter([
        response(calls=[("view", "skill_view", json.dumps({"name": "research"}))]),
        response(calls=[("first-patch", "skill_manage", json.dumps({
            "action": "patch", "name": "research", "old_text": "Check sources.",
            "new_text": "Verify sources."}))]),
        response("first review complete"),
        response(calls=[("patch", "skill_manage", json.dumps({
            "action": "patch", "name": "research", "old_text": "Verify sources.",
            "new_text": "Confirm sources."}))]),
        response("second review complete"),
    ])
    runner = ReviewRunner(lambda **_: next(scripted), "test-model", tmp_path,
                          MemoryStore(tmp_path), library, toolsets=["skills"])

    runner.review([{"role": "user", "content": "Improve the research skill."}])
    runner.review([{"role": "user", "content": "Review a later session."}])

    assert library.view("research")["content"].endswith("Verify sources.")


def test_skill_usage_curator_archive_and_restore(tmp_path):
    library = SkillLibrary(tmp_path)
    for name in ("stale", "archived", "pinned"):
        library.manage("create", name, f"---\nname: {name}\ndescription: Test\n---\n\nDo work.")
    now = datetime(2026, 12, 6, tzinfo=UTC)
    library.record_skill_use("stale", now - timedelta(days=40))
    library.record_skill_use("archived", now - timedelta(days=90))
    library.record_skill_use("pinned", now - timedelta(days=90))
    library.manage("pin", "pinned")
    curator = Curator(library, stale_after_days=30, archive_after_days=60)

    report = curator.run(now=now)
    skipped = curator.maybe_run(now=now + timedelta(minutes=1))
    archived_view = library.manage("restore", "archived")
    usage = library.usage_for("stale")

    assert report["stale"] == ["stale"]
    assert report["archived"] == ["archived"]
    assert skipped is None
    assert usage["view_count"] == 1
    assert library.usage_for("pinned")["pinned"] is True
    assert archived_view["success"] is True
    assert library.view("archived")["success"] is True