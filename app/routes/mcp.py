"""Model Context Protocol (MCP) Streamable HTTP / JSON-RPC 2.0 Blueprint."""

import logging
import uuid
from collections.abc import Callable, Coroutine, Iterable, Mapping
from typing import Protocol

from flask import Blueprint, Response, current_app, jsonify, request
from mcp.server.mcpserver.exceptions import (
    ResourceNotFoundError,
    ToolError,
    UnexpectedResourceError,
    UnexpectedToolError,
)
from werkzeug.exceptions import HTTPException

from ..extensions import limiter
from ..mcp.sync_bridge import invoke_mcp_coroutine
from .security import require_ip_whitelist

logger = logging.getLogger(__name__)

mcp_bp = Blueprint("mcp", __name__)

type ApiResponse = Response | tuple[Response, int]
type JsonDict = dict[str, object]
type JsonRpcParams = dict[str, object]


class _DumpableModel(Protocol):
    """Protocol for MCP SDK response models supporting JSON dict serialization."""

    def model_dump(self, **kwargs: object) -> JsonDict: ...


class _MCPServerProtocol(Protocol):
    """Protocol for the external MCP SDK server instance stored in Flask extensions."""

    def list_tools(self) -> Coroutine[object, object, Iterable[_DumpableModel]]: ...

    def call_tool(
        self, name: str, arguments: Mapping[str, object]
    ) -> Coroutine[object, object, _DumpableModel]: ...

    def list_resources(
        self,
    ) -> Coroutine[object, object, Iterable[_DumpableModel]]: ...

    def read_resource(
        self, uri: str
    ) -> Coroutine[object, object, Iterable[object]]: ...

    def list_prompts(
        self,
    ) -> Coroutine[object, object, Iterable[_DumpableModel]]: ...

    def get_prompt(
        self, name: str, arguments: Mapping[str, object]
    ) -> Coroutine[object, object, _DumpableModel]: ...


def _jsonrpc_error(
    request_id: object, code: int, message: str, data: object = None
) -> JsonDict:
    """Formats a standard JSON-RPC 2.0 error object."""
    error_payload: JsonDict = {"code": code, "message": message}
    if data is not None:
        error_payload["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error_payload}


def _jsonrpc_success(request_id: object, result: object) -> JsonDict:
    """Formats a standard JSON-RPC 2.0 success object."""
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _handle_initialize(server: _MCPServerProtocol, params: JsonRpcParams) -> JsonDict:
    """Handles MCP initialize and discovery methods."""
    del params
    return {
        "protocolVersion": "2024-11-05",
        "capabilities": {
            "tools": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
            "prompts": {"listChanged": False},
        },
        "serverInfo": {
            "name": getattr(server, "name", "croc-trader"),
            "version": getattr(server, "version", "1.0.0"),
        },
        "instructions": getattr(server, "instructions", ""),
    }


def _handle_ping(server: _MCPServerProtocol, params: JsonRpcParams) -> JsonDict:
    """Handles MCP ping method."""
    del server, params
    return {}


def _handle_tools_list(server: _MCPServerProtocol, params: JsonRpcParams) -> JsonDict:
    """Handles MCP tools/list method."""
    del params
    tools = invoke_mcp_coroutine(server.list_tools())
    return {"tools": [tool.model_dump(mode="json", by_alias=True) for tool in tools]}


def _handle_tools_call(server: _MCPServerProtocol, params: JsonRpcParams) -> JsonDict:
    """Handles MCP tools/call method."""
    name = params.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing 'name' in tool call parameters")
    raw_arguments = params.get("arguments", {})
    arguments: Mapping[str, object] = (
        raw_arguments if isinstance(raw_arguments, Mapping) else {}
    )
    logger.debug("Executing MCP tool: %s | arguments: %s", name, arguments)
    result = invoke_mcp_coroutine(server.call_tool(name, arguments))
    logger.debug("MCP tool '%s' execution completed.", name)
    return result.model_dump(mode="json", by_alias=True)


def _handle_resources_list(
    server: _MCPServerProtocol, params: JsonRpcParams
) -> JsonDict:
    """Handles MCP resources/list method."""
    del params
    resources = invoke_mcp_coroutine(server.list_resources())
    return {
        "resources": [
            resource.model_dump(mode="json", by_alias=True) for resource in resources
        ]
    }


def _handle_resources_read(
    server: _MCPServerProtocol, params: JsonRpcParams
) -> JsonDict:
    """Handles MCP resources/read method."""
    uri = params.get("uri")
    if not isinstance(uri, str) or not uri:
        raise ValueError("Missing 'uri' in resource read parameters")
    logger.debug("Reading MCP resource: %s", uri)
    contents = invoke_mcp_coroutine(server.read_resource(uri))
    serialized_contents: list[JsonDict] = []
    for item in contents:
        serialized_contents.append(
            {
                "uri": uri,
                "mimeType": (
                    getattr(item, "mime_type", "application/json") or "application/json"
                ),
                "text": getattr(item, "content", ""),
            }
        )
    return {"contents": serialized_contents}


def _handle_prompts_list(server: _MCPServerProtocol, params: JsonRpcParams) -> JsonDict:
    """Handles MCP prompts/list method."""
    del params
    prompts = invoke_mcp_coroutine(server.list_prompts())
    return {
        "prompts": [prompt.model_dump(mode="json", by_alias=True) for prompt in prompts]
    }


def _handle_prompts_get(server: _MCPServerProtocol, params: JsonRpcParams) -> JsonDict:
    """Handles MCP prompts/get method."""
    name = params.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing 'name' in prompt parameters")
    raw_arguments = params.get("arguments", {})
    arguments: Mapping[str, object] = (
        raw_arguments if isinstance(raw_arguments, Mapping) else {}
    )
    logger.debug("Retrieving MCP prompt: %s | arguments: %s", name, arguments)
    result = invoke_mcp_coroutine(server.get_prompt(name, arguments))
    return result.model_dump(mode="json", by_alias=True)


_MCP_HANDLERS: dict[str, Callable[[_MCPServerProtocol, JsonRpcParams], JsonDict]] = {
    "initialize": _handle_initialize,
    "server/discover": _handle_initialize,
    "ping": _handle_ping,
    "tools/list": _handle_tools_list,
    "tools/call": _handle_tools_call,
    "resources/list": _handle_resources_list,
    "resources/read": _handle_resources_read,
    "prompts/list": _handle_prompts_list,
    "prompts/get": _handle_prompts_get,
}


def _dispatch_method(
    server: _MCPServerProtocol,
    method: str,
    params: JsonRpcParams,
    request_id: object,
) -> tuple[JsonDict, int]:
    """Dispatches a validated JSON-RPC method to its corresponding MCP handler."""
    handler = _MCP_HANDLERS.get(method)
    if not handler:
        logger.warning("Unknown MCP method requested: %s", method)
        return _jsonrpc_error(request_id, -32601, f"Method not found: '{method}'"), 404

    try:
        result = handler(server, params)
        return _jsonrpc_success(request_id, result), 200
    except ValueError as val_err:
        logger.warning("Invalid parameters for MCP method '%s': %s", method, val_err)
        return _jsonrpc_error(request_id, -32602, str(val_err)), 400
    except (UnexpectedToolError, UnexpectedResourceError) as unexpected_err:
        error_id = uuid.uuid4().hex[:8]
        logger.exception(
            "[%s] Unexpected error executing MCP method '%s': %s",
            error_id,
            method,
            unexpected_err,
        )
        return (
            _jsonrpc_error(
                request_id, -32603, f"Internal server error (ref: {error_id})"
            ),
            500,
        )
    except (ToolError, ResourceNotFoundError) as client_err:
        logger.warning(
            "MCP client request rejected for method '%s': %s", method, client_err
        )
        error_code = -32601 if "unknown tool" in str(client_err).lower() else -32602
        status_code = 404 if isinstance(client_err, ResourceNotFoundError) else 400
        return _jsonrpc_error(request_id, error_code, str(client_err)), status_code
    except Exception as error:
        error_id = uuid.uuid4().hex[:8]
        logger.exception(
            "[%s] Internal error processing MCP method '%s': %s",
            error_id,
            method,
            error,
        )
        return (
            _jsonrpc_error(
                request_id, -32603, f"Internal server error (ref: {error_id})"
            ),
            500,
        )


@mcp_bp.route("/mcp", methods=["GET", "POST"])
@limiter.limit("60 per minute")
@require_ip_whitelist(strict=True)
def handle_mcp_request() -> ApiResponse:
    """Streamable HTTP / JSON-RPC 2.0 entrypoint for the MCP Server."""
    mcp_server = current_app.extensions.get("mcp_server")
    if not mcp_server:
        return (
            jsonify(
                {
                    "error": "MCP Domain Server not initialized or disabled in settings.yaml"
                }
            ),
            503,
        )

    if request.method == "GET":
        return (
            jsonify(
                {
                    "status": "healthy",
                    "server": getattr(mcp_server, "name", "croc-trader"),
                    "version": getattr(mcp_server, "version", "1.0.0"),
                    "transport": "streamable-http",
                    "protocol": "MCP JSON-RPC 2.0",
                }
            ),
            200,
        )

    try:
        payload = request.get_json(force=True, silent=True)
    except HTTPException:
        raise
    except Exception:
        payload = None

    if not isinstance(payload, dict):
        return jsonify(_jsonrpc_error(None, -32700, "Parse error: Invalid JSON")), 400

    method = payload.get("method")
    if method and method.startswith("notifications/"):
        logger.debug("Received MCP notification: %s", method)
        return Response("", status=204, mimetype="application/json")

    request_id = payload.get("id")
    if not method:
        return (
            jsonify(
                _jsonrpc_error(request_id, -32600, "Invalid Request: Missing method")
            ),
            400,
        )

    params = payload.get("params", {})
    if not isinstance(params, dict):
        params = {}

    response_payload, status_code = _dispatch_method(
        mcp_server, method, params, request_id
    )
    return jsonify(response_payload), status_code


@mcp_bp.route("/.well-known/oauth-protected-resource", methods=["GET"])
@mcp_bp.route("/.well-known/oauth-protected-resource/mcp", methods=["GET"])
@require_ip_whitelist(strict=True)
def handle_oauth_metadata_discovery() -> ApiResponse:
    """Handles OAuth 2.0 protected resource metadata discovery probes gracefully."""
    return (
        jsonify(
            {
                "resource": request.base_url,
                "auth_methods": ["ip_whitelist"],
                "mcp_endpoint": "/mcp",
            }
        ),
        200,
    )
