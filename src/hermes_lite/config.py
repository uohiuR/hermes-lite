"""Small immutable configuration types for optional integrations."""

from dataclasses import dataclass, field
from typing import Literal, Mapping


@dataclass(frozen=True)
class MCPServer:
    """MCP server connection settings for stdio or streamable HTTP."""

    name: str
    transport: Literal["stdio", "streamable-http"] = "stdio"
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("MCP server name cannot be empty")
        if self.transport not in {"stdio", "streamable-http"}:
            raise ValueError("MCP transport must be 'stdio' or 'streamable-http'")
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio MCP servers require command")
        if self.transport == "streamable-http" and not self.url:
            raise ValueError("streamable-http MCP servers require url")