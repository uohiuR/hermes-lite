"""Optional MCP client hosted on a dedicated asyncio event-loop thread."""

import asyncio
import concurrent.futures
import logging
import os
import re
import threading
from contextlib import AsyncExitStack
from typing import Any

from hermes_lite.config import MCPServer
from hermes_lite.tools.registry import Tool, ToolRegistry

logger = logging.getLogger(__name__)


class MCPClient:
    """Connect configured servers and expose their tools through a synchronous registry."""

    def __init__(self, servers: list[MCPServer], registry: ToolRegistry) -> None:
        self.servers = servers
        self.registry = registry
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None
        self.ready = threading.Event()
        self.sessions: dict[str, Any] = {}
        self.started: concurrent.futures.Future[None] = concurrent.futures.Future()
        self.runner: concurrent.futures.Future[None] | None = None
        self.shutdown_event: asyncio.Event | None = None

    def start(self) -> None:
        if not self.servers:
            return
        self.thread = threading.Thread(target=self._serve_loop, name="hermes-lite-mcp", daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            raise TimeoutError("MCP event loop did not start")
        self.runner = asyncio.run_coroutine_threadsafe(self._run_servers(), self.loop)
        try:
            self.started.result(timeout=60)
        except Exception:
            self.close()
            raise

    def _serve_loop(self) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.ready.set()
        self.loop.run_forever()
        self.loop.close()

    async def _run_servers(self) -> None:
        self.shutdown_event = asyncio.Event()
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            from mcp.client.streamable_http import streamablehttp_client
        except ImportError as exc:
            self.started.set_exception(RuntimeError("MCP support requires `pip install hermes-lite[mcp]`"))
            raise RuntimeError("MCP support requires `pip install hermes-lite[mcp]`") from exc
        try:
            async with AsyncExitStack() as stack:
                for server in self.servers:
                    if server.transport == "stdio":
                        params = StdioServerParameters(command=server.command, args=list(server.args),
                                                       env={**os.environ, **server.env})
                        read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
                    else:
                        read_stream, write_stream, _ = await stack.enter_async_context(
                            streamablehttp_client(server.url, headers=dict(server.headers)))
                    session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                    await session.initialize()
                    self.sessions[server.name] = session
                    response = await session.list_tools()
                    for remote_tool in response.tools:
                        tool_name = remote_tool.name
                        exposed_name = f"mcp_{_slug(server.name)}_{_slug(tool_name)}"
                        description = remote_tool.description or f"MCP tool {tool_name} from {server.name}"
                        schema = remote_tool.inputSchema or {"type": "object", "properties": {}}
                        self.registry.register(Tool(exposed_name, description, schema,
                            lambda _name=server.name, _tool=tool_name, **kwargs: self.call(_name, _tool, kwargs)))
                self.started.set_result(None)
                await self.shutdown_event.wait()
        except Exception as exc:
            if not self.started.done():
                self.started.set_exception(exc)
            raise
        finally:
            self.sessions.clear()

    def call(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> str:
        if self.loop is None or server_name not in self.sessions:
            raise RuntimeError(f"MCP server is not connected: {server_name}")
        future = asyncio.run_coroutine_threadsafe(self._call(server_name, tool_name, arguments), self.loop)
        return future.result(timeout=120)

    async def _call(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> str:
        result = await self.sessions[server_name].call_tool(tool_name, arguments)
        text = "\n".join(getattr(item, "text", str(item)) for item in result.content)
        if getattr(result, "isError", False):
            return f"MCP tool error: {text}"
        return text or "{}"

    def close(self) -> None:
        if self.loop is None or self.thread is None:
            return
        try:
            if self.runner is not None and not self.runner.done() and self.shutdown_event is not None:
                self.loop.call_soon_threadsafe(self.shutdown_event.set)
            if self.runner is not None:
                try:
                    self.runner.result(timeout=15)
                except Exception:
                    logger.warning("MCP connection task ended with an error", exc_info=True)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=10)
            self.loop = None
            self.thread = None


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "tool"