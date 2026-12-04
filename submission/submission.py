"""DASE7506 MP3 entry point: tool-feedback SQL repair agent (no live LLM)."""
import json
from pathlib import Path

from repair_agent.agent import RepairAgent

_DEFAULT = Path(__file__).resolve().parent / "config.json"
_CACHE = {}


def create_agent(checkpoint=None):
    path = Path(checkpoint) if checkpoint is not None else _DEFAULT
    if path not in _CACHE:
        _CACHE[path] = json.loads(path.read_text(encoding="utf-8"))
    return RepairAgent(_CACHE[path])
