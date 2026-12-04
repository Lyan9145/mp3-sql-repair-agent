"""Offline development analysis (NOT part of the agent): grade candidate SQL on all
three instances for train/validation to measure candidate-pool coverage."""
import json, sqlite3, sys, time, hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "mp3_sql"
sys.path.insert(0, str(ROOT.parent))
from mp3_sql.common import result_fingerprint, read_jsonl  # noqa

DATA = ROOT / "data"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
HINTS = json.loads((DATA / "repair_hints.json").read_text())
PUBLIC = json.loads((DATA / "public_results.json").read_text())

_conns = {}


def conn(path):
    if path not in _conns:
        c = sqlite3.connect(Path(path).as_uri() + "?mode=ro&immutable=1", uri=True,
                            check_same_thread=False)
        _conns[path] = c
    return _conns[path]


def run(path, sql):
    c = conn(str(path))
    deadline = time.monotonic() + 1.0
    c.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
    try:
        cur = c.execute(sql)
        rows = cur.fetchmany(5001)
        rows = [["blob:" + v.hex() if isinstance(v, bytes) else v for v in r] for r in rows]
        return {"ok": True, "columns": [d[0] for d in cur.description], "rows": rows,
                "error": None}
    except Exception as e:  # noqa
        return {"ok": False, "columns": [], "rows": [], "error": str(e)}


def load(split):
    rows = read_jsonl(DATA / f"{split}.jsonl")
    refs = json.loads((DATA / f"{split}_references.json").read_text())["tasks"]
    return rows, refs


def grade(row, refs, sql):
    """Returns (public_match, all_correct)."""
    out = []
    for case in refs[row["id"]]:
        r = run(DATA / case["path"], sql)
        out.append(bool(r["ok"] and result_fingerprint(r, row["ordered"]) == case["expected"]))
    return out[0], all(out)
