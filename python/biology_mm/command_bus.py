"""Phase 6.3 — Unified Typed Command Bus & Reproducible `.trium` Script Logger.

Every UI button, Web CLI command, terminal CLI invocation, and Python call parses into
the exact same typed `TriumCommand` (`load`, `refine`, `dock`, `fep`, `run`, `steer`,
`factor`, `quantum`, `export`) and logs a reproducible `.trium` script.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

VALID_VERBS = frozenset({"load", "refine", "dock", "fep", "run", "steer", "factor", "quantum", "export"})


@dataclass
class TriumCommand:
    verb: str
    args: List[str] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)
    raw: str = ""

    def to_trium_line(self) -> str:
        if self.raw.strip():
            return self.raw.strip()
        parts = [self.verb] + [shlex.quote(str(a)) for a in self.args]
        for k, v in sorted(self.kwargs.items()):
            parts.append(f"{k}={v}")
        return " ".join(parts)


def _coerce_value(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def parse_trium_command(text: str) -> TriumCommand:
    """Parse a single `.trium` command line into a validated `TriumCommand`."""
    cleaned = str(text).strip()
    if not cleaned or cleaned.startswith("#"):
        raise ValueError("Empty or comment command")
    tokens = shlex.split(cleaned)
    verb = tokens[0].lower()
    if verb not in VALID_VERBS:
        raise ValueError(f"Unknown TriumCommand verb '{verb}'. Allowed: {sorted(VALID_VERBS)}")
    args: List[str] = []
    kwargs: Dict[str, Any] = {}
    for tok in tokens[1:]:
        if "=" in tok and not tok.startswith("="):
            k, v = tok.split("=", 1)
            kwargs[k.strip()] = _coerce_value(v.strip())
        else:
            args.append(tok)
    return TriumCommand(verb=verb, args=args, kwargs=kwargs, raw=cleaned)


class TriumCommandBus:
    """Typed command dispatcher with reproducible `.trium` script history per session."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[[TriumCommand, Any], Dict[str, Any]]] = {}
        self._history: Dict[str, List[str]] = {}

    def register(self, verb: str, handler: Callable[[TriumCommand, Any], Dict[str, Any]]) -> None:
        v = verb.lower().strip()
        if v not in VALID_VERBS:
            raise ValueError(f"Cannot register unknown verb '{verb}'")
        self._handlers[v] = handler

    def dispatch(self, text_or_cmd: str | TriumCommand, context: Any = None, session_id: str = "default") -> Dict[str, Any]:
        cmd = parse_trium_command(text_or_cmd) if isinstance(text_or_cmd, str) else text_or_cmd
        handler = self._handlers.get(cmd.verb)
        if handler is None:
            raise NotImplementedError(f"No handler registered for command verb '{cmd.verb}'")
        result = handler(cmd, context)
        self._history.setdefault(session_id, []).append(cmd.to_trium_line())
        return {
            "ok": True,
            "verb": cmd.verb,
            "command": cmd.to_trium_line(),
            "result": result,
        }

    def export_script(self, session_id: str = "default") -> str:
        lines = [
            "# Reproducible Biology-MM .trium Session Script (v3.1.0)",
            f"# Session: {session_id}",
        ]
        lines.extend(self._history.get(session_id, []))
        return "\n".join(lines) + "\n"
