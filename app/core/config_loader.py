# app/core/config_loader.py
from __future__ import annotations
import os
import re
import yaml
from pathlib import Path
from typing import Any, Dict

# Matches ${VAR_NAME} or $VAR_NAME in yaml string values
_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _resolve_env_vars(value: Any) -> Any:
    """Recursively walk a parsed YAML structure and expand ${VAR} / $VAR placeholders."""
    if isinstance(value, str):
        def _replace(m: re.Match) -> str:
            var_name = m.group(1) or m.group(2)
            resolved = os.environ.get(var_name)
            if resolved is None:
                import logging
                logging.getLogger(__name__).warning(
                    "config_env_var_missing",
                    extra={"var": var_name, "placeholder": m.group(0)},
                )
                return m.group(0)  # leave placeholder intact so it's visible in logs
            return resolved
        return _ENV_VAR_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    return value


def _deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Merge dict b into dict a (recursive)."""
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml_configs(*paths: str) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for p in paths:
        file_path = Path(p)
        if not file_path.exists():
            import logging
            logging.getLogger(__name__).warning(
                "config_yaml_not_found", extra={"path": str(file_path)}
            )
            continue
        with file_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        data = _resolve_env_vars(data)  # expand ${VAR} placeholders
        merged = _deep_merge(merged, data)
    return merged
