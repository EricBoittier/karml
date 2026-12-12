"""HTTP GET with a generic client name and a small on-disk cache. Imported lazily by the sources."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple

from karml.reference.records import SourceUnavailable

USER_AGENT = "karml-reference"   # generic on purpose: no user, host or repository owner
DEFAULT_TTL_S = 30 * 24 * 3600.0


class Fetched(NamedTuple):
    text: str
    url: str          # final URL after redirects
    retrieved: str    # ISO 8601 UTC, time of the network request
    from_cache: bool


Fetcher = Callable[[str], Fetched]


def cache_dir() -> Path:
    base = os.environ.get("KARML_REFERENCE_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "karml", "reference"
    )
    return Path(base)


def make_fetcher(*, use_cache: bool = True, ttl_s: float = DEFAULT_TTL_S, timeout_s: float = 30.0) -> Fetcher:
    """Return ``fetch(url)``. Cached responses keep the time of the original request."""

    def fetch(url: str) -> Fetched:
        path = cache_dir() / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")
        if use_cache and path.is_file():
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                if time.time() - float(entry["time"]) < ttl_s:
                    return Fetched(entry["text"], entry["url"], entry["retrieved"], True)
            except (ValueError, KeyError, OSError):
                pass   # unreadable cache entry: fetch again
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:   # noqa: S310 (https URLs built by this package)
                raw = response.read()
                final_url = response.geturl()
                charset = response.headers.get_content_charset() or "utf-8"
        except urllib.error.HTTPError as exc:
            raise SourceUnavailable(f"HTTP {exc.code} from {url}", url=url, http_status=exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SourceUnavailable(f"cannot reach {url}: {exc}", url=url) from exc
        text = raw.decode(charset, errors="replace")
        retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if use_cache:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"time": time.time(), "url": final_url, "retrieved": retrieved, "text": text}), encoding="utf-8")
                os.replace(tmp, path)
            except OSError:
                pass   # the cache is an optimisation only
        return Fetched(text, final_url, retrieved, False)

    return fetch
