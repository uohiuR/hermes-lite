import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from hermes_lite import Agent, MCPServer


def test_local_stdio_mcp_tool(tmp_path):
    server_script = Path(__file__).with_name("mcp_stdio_server.py")
    server = MCPServer(name="echo", command=sys.executable, args=(str(server_script),))
    agent = Agent(home=tmp_path, toolsets=[], mcp_servers=[server], client=object())
    try:
        result = agent.registry.call("mcp_echo_greet", {"name": "Hermes"})
        assert "hello Hermes" in result
    finally:
        agent.close()