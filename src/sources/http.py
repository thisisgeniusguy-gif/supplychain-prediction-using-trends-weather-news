"""Cached, retrying HTTP helper shared by every data-source client.

Every response is written to `cache_dir`, so a second run makes no network
calls and the exact data vintage used for the paper can be zipped and shared.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "gim-amlbt-tft-demand/1.0 (academic research)"})


def _cache_path(cache_dir: Path, url: str, params: dict | None, suffix: str) -> Path:
    key = url + json.dumps(params or {}, sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:20]
    return Path(cache_dir) / f"{digest}{suffix}"


def get_bytes(url: str, cache_dir: Path, params: dict | None = None,
              suffix: str = ".bin", retries: int = 4, timeout: int = 60) -> bytes:
    """GET a URL with exponential back-off; return cached bytes when available."""
    path = _cache_path(cache_dir, url, params, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path.read_bytes()

    last_err = None
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 429:                 # rate limited: back off harder
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            path.write_bytes(r.content)
            return r.content
        except requests.RequestException as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}")


def get_json(url: str, cache_dir: Path, params: dict | None = None, **kw):
    return json.loads(get_bytes(url, cache_dir, params, suffix=".json", **kw))
