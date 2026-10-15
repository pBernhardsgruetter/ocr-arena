import json
from pathlib import Path


def read_json(path):
    """Load JSON that is UTF-8, or cp1252 from results written by earlier Windows runs."""
    raw = Path(path).read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(raw.decode("cp1252", errors="replace"))
