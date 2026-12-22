"""Tool-use loop around the Anthropic Messages API. Needs ``pip install anthropic`` and ANTHROPIC_API_KEY."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import Config
from .prompts import system_prompt
from .tools import Workspace, build_tools, dispatch


def _provider_result(text: str, is_error: bool, root: Path) -> str:
    """Avoid sending local exception details and absolute workspace paths to the model.

    This only reduces incidental disclosure. Tool results can still contain project data.
    """
    if is_error:
        return f"{text.partition(':')[0]}: check tool arguments and task files"
    # dispatch produces JSON with ensure_ascii=True, even for non-ASCII directory names.
    prefix = json.dumps(str(root))[1:-1]
    return text.replace(prefix + "/", "./").replace(f'"{prefix}"', '"."')


def run_agent(task: str, workspace: str, cfg: Optional[Config] = None, client: Any = None,
              max_turns: int = 40, on_text: Callable[[str], None] = lambda t: print(t, flush=True),
              on_tool: Callable[[str, dict, bool], None] = lambda n, a, e: print(f"  [tool] {n}{' (error)' if e else ''}", file=sys.stderr)) -> list[dict]:
    """Drive one task to completion. ``client`` is injectable so the loop is testable without network."""
    cfg = cfg or Config.load()
    if client is None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("the agent needs the optional dependency: run python -m pip install '.[agent]' in this source checkout") from exc
        client = anthropic.Anthropic()
    ws = Workspace(workspace)
    tools, handlers = build_tools(ws, cfg)
    messages: list[dict] = [{"role": "user", "content": task}]
    system = system_prompt()
    for _ in range(max_turns):
        response = client.messages.create(model=cfg.anthropic_model, max_tokens=8000, system=system,
                                          tools=tools, messages=messages)
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type == "text":
                on_text(block.text)
            elif block.type == "tool_use":
                text, is_error = dispatch(handlers, block.name, dict(block.input))
                text = _provider_result(text, is_error, ws.root)
                on_tool(block.name, dict(block.input), is_error)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error})
        if response.stop_reason != "tool_use" or not results:
            return messages
        messages.append({"role": "user", "content": results})
    raise RuntimeError(f"agent did not finish within {max_turns} turns")
