"""Typed Model Context Protocol (MCP) JSON-RPC 2.0 wire protocol messages and dispatcher.

Implements strict JSON-RPC 2.0 validation, deterministic canonical serialization,
MCP tool/resource descriptors, and an async/sync protocol handler supporting
``initialize``, ``ping``, ``tools/list``, ``tools/call``, ``resources/list``,
and ``resources/read``.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol

from mcp_orchestrator.resilience import (
    BudgetExceededError,
    CircuitBreakerOpenError,
    RateLimitExceededError,
    SecurityViolationError,
)
from mcp_orchestrator.schema import SchemaValidationError, extract_json_schema


class JSONRPCErrorCode(IntEnum):
    """Standard JSON-RPC 2.0 and MCP server error codes."""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603

    # Server-defined MCP orchestration error codes (-32000 to -32099)
    TOOL_NOT_FOUND = -32001
    CIRCUIT_OPEN = -32002
    RATE_LIMITED = -32003
    BUDGET_EXCEEDED = -32004
    TIMEOUT = -32005
    SECURITY_VIOLATION = -32006
    RESOURCE_NOT_FOUND = -32007


class ProtocolError(ValueError):
    """Raised when a JSON-RPC 2.0 / MCP wire message fails structural validation."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code = int(code)
        self.message = message
        self.data = data
        super().__init__(f"[{self.code}] {self.message}")

    def to_rpc_error(self) -> JSONRPCError:
        return JSONRPCError(code=self.code, message=self.message, data=self.data)


def _validate_rpc_id(request_id: Any) -> str | int | None:
    if request_id is None:
        return None
    if isinstance(request_id, bool) or not isinstance(request_id, (str, int)):
        raise ProtocolError(
            JSONRPCErrorCode.INVALID_REQUEST,
            f"JSON-RPC 'id' must be string, integer, or null; got {type(request_id).__name__}",
        )
    return request_id


def canonical_json(obj: Any) -> str:
    """Serialize an object into deterministic canonical JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class JSONRPCError:
    """JSON-RPC 2.0 error object."""

    code: int
    message: str
    data: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.code, bool) or not isinstance(self.code, int):
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC error 'code' must be an integer")
        if not isinstance(self.message, str) or not self.message:
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC error 'message' must be a non-empty string"
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JSONRPCError:
        if not isinstance(data, Mapping):
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC error must be an object")
        if "code" not in data or "message" not in data:
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC error requires 'code' and 'message'"
            )
        return cls(code=data["code"], message=data["message"], data=data.get("data"))


@dataclass(frozen=True, slots=True)
class JSONRPCRequest:
    """JSON-RPC 2.0 request (or notification when ``id is None``)."""

    method: str
    params: dict[str, Any] | list[Any] | None = None
    id: str | int | None = None
    jsonrpc: str = "2.0"

    def __post_init__(self) -> None:
        if self.jsonrpc != "2.0":
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST,
                f"JSON-RPC version must be '2.0', got {self.jsonrpc!r}",
            )
        if not isinstance(self.method, str) or not self.method.strip():
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC 'method' must be a non-empty string"
            )
        _validate_rpc_id(self.id)
        if self.params is not None and not isinstance(self.params, (dict, list)):
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_PARAMS,
                f"JSON-RPC 'params' must be an object or array, got {type(self.params).__name__}",
            )

    @property
    def is_notification(self) -> bool:
        return self.id is None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": self.jsonrpc, "method": self.method}
        if self.params is not None:
            payload["params"] = self.params
        if self.id is not None:
            payload["id"] = self.id
        return payload

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JSONRPCRequest:
        if not isinstance(data, Mapping):
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC request must be a JSON object")
        if data.get("jsonrpc") != "2.0":
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "Missing or invalid 'jsonrpc' version (expected '2.0')"
            )
        if "method" not in data:
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "Missing required field 'method'")
        return cls(
            method=data["method"],
            params=data.get("params"),
            id=data.get("id"),
            jsonrpc=data["jsonrpc"],
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> JSONRPCRequest:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(JSONRPCErrorCode.PARSE_ERROR, f"Invalid JSON payload: {exc.msg}") from exc
        if not isinstance(parsed, Mapping):
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC request payload must be a JSON object"
            )
        return cls.from_dict(parsed)


@dataclass(frozen=True, slots=True)
class JSONRPCResponse:
    """JSON-RPC 2.0 response carrying either ``result`` or ``error`` (mutually exclusive)."""

    id: str | int | None
    result: Any = None
    error: JSONRPCError | None = None
    jsonrpc: str = "2.0"

    def __post_init__(self) -> None:
        if self.jsonrpc != "2.0":
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST,
                f"JSON-RPC version must be '2.0', got {self.jsonrpc!r}",
            )
        _validate_rpc_id(self.id)
        if self.error is not None and self.result is not None:
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST,
                "JSON-RPC response cannot contain both 'result' and 'error'",
            )
        if self.error is not None and not isinstance(self.error, JSONRPCError):
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "'error' must be a JSONRPCError instance")

    @property
    def is_error(self) -> bool:
        return self.error is not None

    @classmethod
    def ok(cls, request_id: str | int | None, result: Any) -> JSONRPCResponse:
        return cls(id=request_id, result=result, error=None)

    @classmethod
    def fail(
        cls,
        request_id: str | int | None,
        code: int,
        message: str,
        data: Any = None,
    ) -> JSONRPCResponse:
        return cls(id=request_id, result=None, error=JSONRPCError(code=code, message=message, data=data))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            payload["error"] = self.error.to_dict()
        else:
            payload["result"] = self.result
        return payload

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JSONRPCResponse:
        if not isinstance(data, Mapping):
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC response must be an object")
        if data.get("jsonrpc") != "2.0":
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "Missing or invalid 'jsonrpc' version (expected '2.0')"
            )
        if "id" not in data:
            raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC response requires 'id'")
        has_result = "result" in data
        has_error = "error" in data
        if has_result == has_error:
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST,
                "JSON-RPC response must contain exactly one of 'result' or 'error'",
            )
        if has_error:
            return cls(
                id=data["id"],
                error=JSONRPCError.from_dict(data["error"]),
                jsonrpc=data["jsonrpc"],
            )
        return cls(id=data["id"], result=data["result"], jsonrpc=data["jsonrpc"])

    @classmethod
    def from_json(cls, raw: str | bytes) -> JSONRPCResponse:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(JSONRPCErrorCode.PARSE_ERROR, f"Invalid JSON payload: {exc.msg}") from exc
        if not isinstance(parsed, Mapping):
            raise ProtocolError(
                JSONRPCErrorCode.INVALID_REQUEST, "JSON-RPC response payload must be a JSON object"
            )
        return cls.from_dict(parsed)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """MCP Tool descriptor with multi-server namespace and orchestration metadata."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    server: str = "default"
    tags: tuple[str, ...] = ()
    estimated_cost_usd: float = 0.0
    timeout_seconds: float | None = None
    fallback_tool: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolSpec.name must be a non-empty string")
        if not isinstance(self.server, str) or not self.server.strip():
            raise ValueError("ToolSpec.server must be a non-empty string")
        if "." in self.name:
            raise ValueError("ToolSpec.name must not contain '.' (use ToolSpec.server for namespacing)")
        if self.estimated_cost_usd < 0:
            raise ValueError("ToolSpec.estimated_cost_usd must be >= 0")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("ToolSpec.timeout_seconds must be > 0")
        resolved = extract_json_schema(self.input_schema)
        object.__setattr__(self, "input_schema", resolved)
        object.__setattr__(self, "tags", tuple(self.tags))

    @property
    def qualified_name(self) -> str:
        return f"{self.server}.{self.name}"

    def to_mcp_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.qualified_name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }
        annotations: dict[str, Any] = {
            "server": self.server,
            "tool": self.name,
            "estimatedCostUsd": self.estimated_cost_usd,
        }
        if self.tags:
            annotations["tags"] = list(self.tags)
        if self.fallback_tool:
            annotations["fallbackTool"] = self.fallback_tool
        payload["annotations"] = annotations
        return payload

    @classmethod
    def from_mcp_dict(cls, data: Mapping[str, Any]) -> ToolSpec:
        raw_name = str(data["name"])
        annotations = data.get("annotations", {}) or {}
        if "." in raw_name:
            server, name = raw_name.split(".", 1)
        else:
            server = str(annotations.get("server", "default"))
            name = raw_name
        return cls(
            name=name,
            server=server,
            description=str(data.get("description", "")),
            input_schema=dict(data.get("inputSchema", {"type": "object", "properties": {}})),
            tags=tuple(annotations.get("tags", ())),
            estimated_cost_usd=float(annotations.get("estimatedCostUsd", 0.0)),
            fallback_tool=annotations.get("fallbackTool"),
        )


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Structured tool invocation request."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    traceparent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "name": self.name,
            "arguments": self.arguments,
        }
        if self.traceparent is not None:
            payload["traceparent"] = self.traceparent
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        args = data.get("arguments", {})
        if not isinstance(args, Mapping):
            raise ProtocolError(JSONRPCErrorCode.INVALID_PARAMS, "ToolCall 'arguments' must be an object")
        return cls(
            name=str(data["name"]),
            arguments=dict(args),
            call_id=str(data.get("call_id") or uuid.uuid4().hex[:16]),
            traceparent=data.get("traceparent"),
        )


@dataclass(frozen=True, slots=True)
class ToolResult:
    """MCP-compliant tool invocation result with structured content and telemetry metadata."""

    call_id: str
    tool_name: str
    content: list[dict[str, Any]]
    is_error: bool = False
    structured_content: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        *,
        call_id: str,
        tool_name: str,
        text: str,
        is_error: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> ToolResult:
        return cls(
            call_id=call_id,
            tool_name=tool_name,
            content=[{"type": "text", "text": text}],
            is_error=is_error,
            structured_content=None,
            metadata=dict(metadata) if metadata else {},
        )

    @classmethod
    def from_value(
        cls,
        *,
        call_id: str,
        tool_name: str,
        value: Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> ToolResult:
        if isinstance(value, ToolResult):
            merged_meta = {**value.metadata, **(dict(metadata) if metadata else {})}
            return ToolResult(
                call_id=value.call_id or call_id,
                tool_name=value.tool_name or tool_name,
                content=list(value.content),
                is_error=value.is_error,
                structured_content=value.structured_content,
                metadata=merged_meta,
            )
        if isinstance(value, str):
            return cls.from_text(call_id=call_id, tool_name=tool_name, text=value, metadata=metadata)
        rendered = canonical_json(value)
        return cls(
            call_id=call_id,
            tool_name=tool_name,
            content=[{"type": "text", "text": rendered}],
            is_error=False,
            structured_content=value,
            metadata=dict(metadata) if metadata else {},
        )

    def to_mcp_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "content": self.content,
            "isError": self.is_error,
            "_meta": {
                "callId": self.call_id,
                "toolName": self.tool_name,
                **self.metadata,
            },
        }
        if self.structured_content is not None:
            payload["structuredContent"] = self.structured_content
        return payload

    @classmethod
    def from_mcp_dict(cls, data: Mapping[str, Any]) -> ToolResult:
        meta = dict(data.get("_meta", {}) or {})
        call_id = str(meta.pop("callId", ""))
        tool_name = str(meta.pop("toolName", ""))
        return cls(
            call_id=call_id,
            tool_name=tool_name,
            content=list(data.get("content", [])),
            is_error=bool(data.get("isError", False)),
            structured_content=data.get("structuredContent"),
            metadata=meta,
        )


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    """MCP Resource descriptor exposed via ``resources/list`` and ``resources/read``."""

    uri: str
    name: str
    description: str = ""
    mime_type: str = "text/plain"
    server: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.uri, str) or "://" not in self.uri:
            raise ValueError(f"ResourceSpec.uri must be a valid URI (e.g. 'mcp://...'), got {self.uri!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ResourceSpec.name must be a non-empty string")

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
        }

    @classmethod
    def from_mcp_dict(cls, data: Mapping[str, Any], *, server: str = "default") -> ResourceSpec:
        return cls(
            uri=str(data["uri"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            mime_type=str(data.get("mimeType", "text/plain")),
            server=server,
        )


class MCPBackend(Protocol):
    """Structural protocol satisfied by :class:`~mcp_orchestrator.router.MCPAgentRouter`."""

    def list_tools(self, server: str | None = None) -> list[ToolSpec]: ...

    async def call_tool_async(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        trace_context: Any = None,
    ) -> ToolResult: ...

    def list_resources(self, server: str | None = None) -> list[ResourceSpec]: ...

    async def read_resource_async(self, uri: str) -> tuple[ResourceSpec, str]: ...


class MCPProtocolHandler:
    """JSON-RPC 2.0 protocol server handler for MCP requests."""

    PROTOCOL_VERSION = "2025-03-26"

    def __init__(
        self,
        backend: MCPBackend,
        *,
        server_name: str = "mcp-agent-orchestrator-sdk",
        server_version: str = "0.1.0",
    ) -> None:
        self.backend = backend
        self.server_name = server_name
        self.server_version = server_version

    async def handle_request_async(
        self,
        request: JSONRPCRequest | Mapping[str, Any] | str | bytes,
    ) -> JSONRPCResponse | None:
        """Process a JSON-RPC 2.0 MCP request and return a response (or ``None`` for notifications)."""
        req_id: str | int | None = None
        try:
            if isinstance(request, (str, bytes)):
                rpc_req = JSONRPCRequest.from_json(request)
            elif isinstance(request, Mapping):
                rpc_req = JSONRPCRequest.from_dict(request)
            elif isinstance(request, JSONRPCRequest):
                rpc_req = request
            else:
                raise ProtocolError(JSONRPCErrorCode.INVALID_REQUEST, "Unsupported request type")
            req_id = rpc_req.id
        except ProtocolError as exc:
            return JSONRPCResponse(id=req_id, error=exc.to_rpc_error())

        if rpc_req.is_notification:
            # Notifications receive no response per JSON-RPC 2.0 spec.
            return None

        params = rpc_req.params if isinstance(rpc_req.params, Mapping) else {}
        if rpc_req.params is not None and not isinstance(rpc_req.params, Mapping):
            return JSONRPCResponse.fail(
                req_id,
                JSONRPCErrorCode.INVALID_PARAMS,
                "MCP methods require named object parameters",
            )

        try:
            result = await self._dispatch(rpc_req.method, params)
            return JSONRPCResponse.ok(req_id, result)
        except ProtocolError as exc:
            return JSONRPCResponse(id=req_id, error=exc.to_rpc_error())
        except SchemaValidationError as exc:
            return JSONRPCResponse.fail(req_id, JSONRPCErrorCode.INVALID_PARAMS, str(exc), data=exc.to_dict())
        except SecurityViolationError as exc:
            return JSONRPCResponse.fail(
                req_id,
                JSONRPCErrorCode.SECURITY_VIOLATION,
                str(exc),
                data={"path": exc.path, "category": exc.category, "pattern": exc.pattern},
            )
        except CircuitBreakerOpenError as exc:
            return JSONRPCResponse.fail(
                req_id,
                JSONRPCErrorCode.CIRCUIT_OPEN,
                str(exc),
                data={"tool": exc.tool_name, "retry_after_seconds": round(exc.retry_after_seconds, 3)},
            )
        except RateLimitExceededError as exc:
            return JSONRPCResponse.fail(
                req_id,
                JSONRPCErrorCode.RATE_LIMITED,
                str(exc),
                data={"key": exc.key, "retry_after_seconds": round(exc.retry_after_seconds, 3)},
            )
        except BudgetExceededError as exc:
            return JSONRPCResponse.fail(
                req_id,
                JSONRPCErrorCode.BUDGET_EXCEEDED,
                str(exc),
                data={"reason": exc.reason, "limit": exc.limit, "current": exc.current},
            )
        except TimeoutError as exc:
            return JSONRPCResponse.fail(req_id, JSONRPCErrorCode.TIMEOUT, str(exc))
        except LookupError as exc:
            code = (
                JSONRPCErrorCode.RESOURCE_NOT_FOUND
                if rpc_req.method.startswith("resources/")
                else JSONRPCErrorCode.TOOL_NOT_FOUND
            )
            return JSONRPCResponse.fail(req_id, code, str(exc))
        except Exception as exc:
            return JSONRPCResponse.fail(
                req_id,
                JSONRPCErrorCode.INTERNAL_ERROR,
                f"Internal MCP execution error: {exc}",
            )

    def handle_request(
        self,
        request: JSONRPCRequest | Mapping[str, Any] | str | bytes,
    ) -> JSONRPCResponse | None:
        """Synchronous convenience wrapper around :meth:`handle_request_async`."""
        return asyncio.run(self.handle_request_async(request))

    async def _dispatch(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {
                    "name": self.server_name,
                    "version": self.server_version,
                },
            }

        if method == "ping":
            return {}

        if method == "tools/list":
            server_filter = params.get("server")
            if server_filter is not None and not isinstance(server_filter, str):
                raise ProtocolError(JSONRPCErrorCode.INVALID_PARAMS, "'server' filter must be a string")
            tools = self.backend.list_tools(server=server_filter)
            return {"tools": [tool.to_mcp_dict() for tool in tools]}

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ProtocolError(
                    JSONRPCErrorCode.INVALID_PARAMS, "tools/call requires non-empty string 'name'"
                )
            arguments = params.get("arguments", {})
            if not isinstance(arguments, Mapping):
                raise ProtocolError(
                    JSONRPCErrorCode.INVALID_PARAMS, "tools/call 'arguments' must be an object"
                )
            meta = params.get("_meta", {})
            traceparent = meta.get("traceparent") if isinstance(meta, Mapping) else None
            tool_result = await self.backend.call_tool_async(
                tool_name,
                arguments,
                trace_context=traceparent,
            )
            return tool_result.to_mcp_dict()

        if method == "resources/list":
            server_filter = params.get("server")
            if server_filter is not None and not isinstance(server_filter, str):
                raise ProtocolError(JSONRPCErrorCode.INVALID_PARAMS, "'server' filter must be a string")
            resources = self.backend.list_resources(server=server_filter)
            return {"resources": [res.to_mcp_dict() for res in resources]}

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri.strip():
                raise ProtocolError(
                    JSONRPCErrorCode.INVALID_PARAMS, "resources/read requires non-empty string 'uri'"
                )
            spec, content = await self.backend.read_resource_async(uri)
            return {
                "contents": [
                    {
                        "uri": spec.uri,
                        "mimeType": spec.mime_type,
                        "text": content,
                    }
                ]
            }

        raise ProtocolError(JSONRPCErrorCode.METHOD_NOT_FOUND, f"Unknown MCP method: {method!r}")
