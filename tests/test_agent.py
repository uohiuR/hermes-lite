import json
from types import SimpleNamespace

from hermes_lite import Agent, ToolRegistry, tool
from hermes_lite.compression import compress_messages


def response(content=None, calls=None):
    function_calls = [SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
                      for call_id, name, arguments in calls or []]
    message = SimpleNamespace(content=content, tool_calls=function_calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_plain_text_response_and_history(tmp_path):
    client = FakeClient(response("first"), response("second"))
    agent = Agent(home=tmp_path, toolsets=[], client=client)

    assert agent.chat("hello") == "first"
    result = agent.run("again")

    assert result.content == "second"
    assert any(item["role"] == "assistant" and item["content"] == "first"
               for item in client.calls[1]["messages"])


def test_tool_call_then_final_answer(tmp_path):
    client = FakeClient(response(calls=[("call-1", "multiply", '{"a": 6, "b": 7}')]),
                        response("42"))

    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two integers."""
        return a * b

    agent = Agent(home=tmp_path, toolsets=[], tools=[multiply], client=client)
    result = agent.run("multiply")

    assert result.content == "42"
    assert result.tool_calls == 1
    assert result.messages[-2]["role"] == "tool"
    assert result.messages[-2]["content"] == "42"


def test_tool_decorator_exports_typed_schema():
    @tool
    def lookup(name: str, limit: int = 5) -> list[str]:
        """Look up items.

        Args:
            name: Search phrase.
            limit: Maximum number of items.
        """
        return [name] * limit

    registry = ToolRegistry()
    registry.register(lookup)
    schema = registry.schemas()[0]["function"]

    assert schema["name"] == "lookup"
    assert schema["parameters"]["properties"]["name"]["type"] == "string"
    assert schema["parameters"]["properties"]["limit"]["type"] == "integer"
    assert schema["parameters"]["properties"]["name"]["description"] == "Search phrase."
    assert schema["parameters"]["required"] == ["name"]


def test_unknown_tool_and_invalid_json_arguments_are_json_errors():
    registry = ToolRegistry()
    assert "Unknown tool" in json.loads(registry.call("missing", "{}"))["error"]

    @tool
    def noop() -> str:
        """Return a fixed value."""
        return "ok"

    registry.register(noop)
    assert "error" in json.loads(registry.call("noop", "not-json"))


def test_memory_add_limit_patch_and_error_results(tmp_path):
    agent = Agent(home=tmp_path, toolsets=["memory"], client=FakeClient())
    registry = agent.registry
    schema = registry.get("memory").parameters
    added = json.loads(registry.call("memory", {"target": "memory", "operations": [
        {"action": "add", "content": "Prefers concise answers"}]}))
    oversized = json.loads(registry.call("memory", {"target": "memory", "operations": [
        {"action": "add", "content": "x" * 2201}]}))
    patched = json.loads(registry.call("memory", {"target": "memory", "operations": [
        {"action": "patch", "old_text": "concise", "content": "brief"}]}))

    assert schema["required"] == ["target", "operations"]
    assert added["success"] is True
    assert oversized["success"] is False
    assert patched["success"] is True
    assert agent.memory.snapshot().memory == "Prefers brief answers"


def test_memory_prompt_snapshot_changes_only_after_reset(tmp_path):
    client = FakeClient(response("first"), response("second"), response("third"))
    agent = Agent(home=tmp_path, toolsets=["memory"], client=client)
    agent.chat("one")
    agent.registry.call("memory", {"target": "memory", "operations": [
        {"action": "add", "content": "Stable note"}]})
    agent.chat("two")
    first_system = client.calls[0]["messages"][0]["content"]
    second_system = client.calls[1]["messages"][0]["content"]
    agent.reset()
    agent.chat("three")
    third_system = client.calls[2]["messages"][0]["content"]

    assert first_system == second_system
    assert "Stable note" not in first_system
    assert "Stable note" in third_system


def test_skill_create_view_patch_and_path_traversal(tmp_path):
    agent = Agent(home=tmp_path, toolsets=["skills"], client=FakeClient())
    registry = agent.registry
    created = json.loads(registry.call("skill_manage", {
        "action": "create", "name": "writing", "content": "---\nname: writing-guide\ndescription: Writing\n---\n\nUse active voice."}))
    listed = json.loads(registry.call("skills_list", "{}"))
    viewed = json.loads(registry.call("skill_view", {"name": "writing-guide"}))
    patched = json.loads(registry.call("skill_manage", {
        "action": "patch", "name": "writing-guide", "old_text": "active voice", "new_text": "plain language"}))
    escaped = json.loads(registry.call("skill_manage", {
        "action": "write_file", "name": "writing-guide", "file_path": "../outside.txt", "content": "bad"}))

    assert created["success"] is True
    assert listed[0]["name"] == "writing-guide"
    assert "Use active voice" in viewed["content"]
    assert patched["success"] is True
    assert escaped["success"] is False
    assert not (tmp_path / "outside.txt").exists()


def test_file_toolset_exposes_planned_names(tmp_path):
    agent = Agent(home=tmp_path, toolsets=["file"], client=FakeClient())
    names = {schema["function"]["name"] for schema in agent.registry.schemas()}

    assert {"read_file", "write_file", "patch", "search_files"} <= names
    agent.registry.call("write_file", {"path": "note.txt", "content": "before"})
    result = json.loads(agent.registry.call("patch", {
        "path": "note.txt", "old_text": "before", "new_text": "after"}))
    assert result["success"] is True
    assert agent.registry.call("read_file", {"path": "note.txt"}) == "after"


def test_tool_iteration_limit(tmp_path):
    client = FakeClient(
        response(calls=[("call-1", "noop", "{}")]),
        response(calls=[("call-2", "noop", "{}")]),
    )

    @tool
    def noop() -> str:
        """Do nothing."""
        return "ok"

    result = Agent(home=tmp_path, toolsets=[], tools=[noop], max_iterations=2, client=client).run("loop")
    assert result.iterations == 2
    assert "maximum of 2" in result.content


def test_compression_keeps_tool_call_and_result_together():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "initial"},
        {"role": "user", "content": "old context " * 20},
        {"role": "assistant", "tool_calls": [{"id": "call-2", "type": "function",
                                                    "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call-2", "content": "result"},
    ]
    compressed = compress_messages(messages, lambda _: "summary", threshold=1, keep_recent=1)

    assistant_calls = [call["id"] for item in compressed for call in item.get("tool_calls", [])]
    tool_results = [item["tool_call_id"] for item in compressed if item.get("role") == "tool"]
    assert assistant_calls == tool_results == ["call-2"]
    assert any("summary" in item.get("content", "") for item in compressed)


def test_synchronous_review_can_add_memory(tmp_path):
    client = FakeClient(
        response("session answer"),
        response(calls=[("review-1", "memory", '{"action":"add","content":"Use metric units"}')]),
        response("saved"),
    )
    agent = Agent(home=tmp_path, client=client, self_evolve=True, review_interval=1,
                  synchronous_review=True)

    assert agent.chat("How do you record measurements?") == "session answer"
    assert agent.memory.snapshot().memory == "Use metric units"
    assert "terminal" not in {schema["function"]["name"] for schema in agent._review_runner.registry.schemas()}