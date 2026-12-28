import hashlib
import json
import os
from pathlib import Path


def make_key(**parts) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, cache_dir):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, key):
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key):
        p = self._path(key)
        if p.exists():
            self.hits += 1
            return json.loads(p.read_text(encoding="utf-8"))["value"]
        self.misses += 1
        return None

    def set(self, key, value, meta=None):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"value": value, "meta": meta or {}}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, p)
