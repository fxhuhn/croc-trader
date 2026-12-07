"""Synchronous bridge isolating external MCP SDK coroutine execution.

Croc-Trader itself is strictly synchronous. The official `mcp` Python SDK
exposes protocol dispatch methods (`list_tools`, `call_tool`, `list_resources`,
`read_resource`, `list_prompts`, `get_prompt`) exclusively as coroutines.
This module encapsulates the single `asyncio.run` boundary so Flask routes and
domain services remain completely free of `asyncio`.
"""

import asyncio
from collections.abc import Coroutine
from typing import Any


def invoke_mcp_coroutine[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """Executes an external MCP SDK coroutine synchronously."""
    return asyncio.run(coroutine)
