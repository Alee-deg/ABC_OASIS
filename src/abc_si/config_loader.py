"""Configuration loader for config.yaml.

Uses PyYAML (`yaml.safe_load`) when installed, and includes a clean built-in
fallback parser for simple nested YAML mappings/lists so the repository remains
runnable even in minimal offline Python environments.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, Union


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s in ("null", "Null", "NULL", "~", ""):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith("[") and s.endswith("]")) or (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        return ast.literal_eval(s)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _simple_yaml_load(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack: list[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        content = cleaned.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        if ":" not in content:
            raise ValueError(f"Unsupported YAML line: {raw!r}")
        key, rest = content.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if rest == "":
            new_dict: Dict[str, Any] = {}
            stack[-1][1][key] = new_dict
            stack.append((indent, new_dict))
        else:
            stack[-1][1][key] = _parse_scalar(rest)
    return root


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and return the dictionary parsed from `config.yaml`."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = _simple_yaml_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}")
    return data
