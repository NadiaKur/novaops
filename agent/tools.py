"""Tools come from the MCP server; the caller's identity rides on the connection.

The model is bound to tool SCHEMAS (identical for everyone). The tool CALLS run
through an MCP client whose every request carries the `x-novaops-caller` header for
the current turn's caller. So the permission boundary on the server sees the real
caller, and nothing the model writes can change who that is.
"""

import contextvars
import json

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.shared._httpx_utils import create_mcp_http_client

import config

# The current turn's request id. runtime._run sets it; every MCP request made while the
# turn runs (model tool calls and application calls alike) carries it in a header, so
# the server can stamp it on the rows it writes. Clients are cached per caller, so the
# id cannot be a fixed header: it is read per request from this context variable.
REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)


async def _stamp_request_id(request: httpx.Request) -> None:
    if rid := REQUEST_ID.get():
        request.headers[config.REQUEST_HEADER] = rid


def _http_client(headers=None, timeout=None, auth=None) -> httpx.AsyncClient:
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.event_hooks["request"].append(_stamp_request_id)
    return client


class ToolRefused(RuntimeError):
    """A tool call application code made was refused or failed; the message says why."""


class ToolProvider:
    def __init__(self, url: str = config.MCP_URL):
        self.url = url
        self._by_caller: dict[str, dict] = {}

    async def tools_for(self, caller_id: str | None) -> dict:
        """name -> tool, for one caller. Cached per caller; refuses to return nothing."""
        key = caller_id or ""
        if key not in self._by_caller:
            headers = {config.CALLER_HEADER: caller_id} if caller_id else {}
            client = MultiServerMCPClient(
                {"novaops": {"url": self.url, "transport": "streamable_http", "headers": headers,
                              "httpx_client_factory": _http_client}}
            )
            tools = await client.get_tools()
            if not tools:
                # An agent with zero tools does not fail; it answers confidently with no
                # lookup at all. Refuse instead (Lesson 12, load_tools).
                raise RuntimeError(f"MCP server at {self.url} returned no tools")
            self._by_caller[key] = {t.name: t for t in tools}
        return self._by_caller[key]

    async def schemas(self) -> list:
        """The tool definitions to bind to the model (caller-independent)."""
        return list((await self.tools_for(None)).values())

    async def call(self, name: str, args: dict, caller_id: str | None):
        """Application code calling a tool directly (the APP_TOOLS: approvals), as `caller_id`.
        Same MCP boundary and caller header as the model's calls. Returns parsed JSON;
        a refusal from the server raises ToolRefused with its message."""
        tool = (await self.tools_for(caller_id)).get(name)
        if tool is None:
            raise ToolRefused(f"no tool {name!r} on the server")
        try:
            content = await tool.ainvoke(args)
        except Exception as exc:     # ToolException from the adapter carries the server's message
            raise ToolRefused(str(exc)) from exc
        if isinstance(content, tuple):          # (content, artifact)
            content = content[0]
        if isinstance(content, list):
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError):
            if isinstance(content, str) and "Refused:" in content:
                raise ToolRefused(content.split("Refused:", 1)[1].strip())
            raise ToolRefused(f"{name} returned something that is not JSON: {str(content)[:200]}")

    async def healthy(self, timeout: float = 3.0) -> bool:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                (await client.get(self.url.removesuffix("/mcp") + "/health")).raise_for_status()
            return True
        except httpx.HTTPError:
            return False
