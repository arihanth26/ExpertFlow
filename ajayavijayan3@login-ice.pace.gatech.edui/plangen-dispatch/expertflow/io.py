"""Small IO helpers."""
import json
from pathlib import Path


def read_jsonl(path):
    """Read JSON Lines splitting on newline only (records may contain U+2028 and similar)."""
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]
