"""Published model checkpoints on the Hugging Face Hub: list, download, verify, resolve.

The trained models of the karml papers live in one public Hugging Face repository. This module
knows that repository at one pinned revision through a bundled index
(``published_models.json``: every model, its files, their SHA-256 and sizes), so that

- listing works offline (``karml env --models``),
- a download is verified file by file against the index, and
- a run that names ``hf:<model>`` always loads the same bytes.

Nothing is downloaded implicitly: :func:`resolve_published_checkpoint` only returns files that
:func:`fetch_model` has put in the cache, and says how to fetch them otherwise. Compute nodes
often have no network.

Cache layout: ``<cache>/<repo>/<revision>/<model>/<file>``, with ``<cache>`` from
``KARML_MODELS_CACHE``, else ``$XDG_CACHE_HOME/karml/models``, else ``~/.cache/karml/models``.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

__all__ = [
    "HF_PREFIX",
    "FetchRecord",
    "PublishedModelError",
    "cache_root",
    "fetch_model",
    "load_index",
    "model_dir",
    "model_status",
    "published_models_report",
    "resolve_published_checkpoint",
]

INDEX_PATH = Path(__file__).resolve().parent / "published_models.json"
HF_PREFIX = "hf:"
USER_AGENT = "karml-models"   # generic on purpose: no user, host or account detail
_CHUNK = 1 << 20

Opener = Callable[[str], Iterator[bytes]]


class PublishedModelError(RuntimeError):
    """Unknown model, missing download, failed transfer or checksum mismatch."""


def load_index() -> dict[str, Any]:
    """The bundled index: ``repo``, ``revision`` and ``models`` (name -> metadata and files)."""
    with INDEX_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def cache_root() -> Path:
    explicit = (os.environ.get("KARML_MODELS_CACHE") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "karml" / "models"


def model_dir(name: str, index: dict[str, Any] | None = None) -> Path:
    """Cache folder of one model at the pinned revision (it may not exist yet)."""
    index = load_index() if index is None else index
    return cache_root() / index["repo"].replace("/", "--") / index["revision"] / name


def _entry(name: str, index: dict[str, Any]) -> dict[str, Any]:
    try:
        return index["models"][name]
    except KeyError:
        import difflib

        close = difflib.get_close_matches(name, index["models"], n=4)
        hint = f" Did you mean: {', '.join(close)}?" if close else " List them with: karml env --models"
        raise PublishedModelError(f"unknown published model {name!r}.{hint}") from None


def model_status(name: str, index: dict[str, Any] | None = None) -> dict[str, Any]:
    """Download state of one model: files present with the indexed size (hashes are checked at fetch)."""
    index = load_index() if index is None else index
    entry = _entry(name, index)
    root = model_dir(name, index)
    present = 0
    for rel, (_sha, size) in entry["files"].items():
        path = root / rel
        if path.is_file() and path.stat().st_size == size:
            present += 1
    total = len(entry["files"])
    return {
        "name": name,
        "title": entry["title"],
        "family": entry["family"],
        "format": entry["format"],
        "epoch": entry["epoch"],
        "n_files": total,
        "size_bytes": sum(size for _sha, size in entry["files"].values()),
        "downloaded": total > 0 and present == total,
        "n_present": present,
        "path": str(root),
        "checkpoint": str(_checkpoint_path(name, entry, root)) if total else None,
    }


def _checkpoint_path(name: str, entry: dict[str, Any], root: Path) -> Path:
    """What ``--checkpoint`` should receive: the portable JSON when there is one, else the Orbax epoch folder."""
    points = [p for p in entry["entry_points"] if p != "config.yaml"]
    portable = [p for p in points if p.endswith(".json") and p in entry["files"]]
    if portable:
        return root / portable[0]
    orbax = [p for p in points if p.startswith("orbax/")]
    if orbax:
        return root / orbax[0]
    if points:
        return root / points[0]
    raise PublishedModelError(f"published model {name!r} names no checkpoint file")


def _open_url(url: str) -> Iterator[bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:   # noqa: S310 (https URL built from the bundled index)
        while True:
            chunk = response.read(_CHUNK)
            if not chunk:
                return
            yield chunk


@dataclass(frozen=True)
class FetchRecord:
    model: str
    file: str
    action: str        # "downloaded" | "present" | "failed"
    size: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_model(
    name: str,
    *,
    index: dict[str, Any] | None = None,
    opener: Opener | None = None,
    verify_present: bool = True,
) -> list[FetchRecord]:
    """Download the files of one model into the cache and verify each against the index.

    A file already present with the right SHA-256 is kept. A download is written beside its
    target and renamed only after its hash matches, so an interrupted or corrupted transfer
    never leaves a file that looks complete. Failures are returned as records with
    ``action == "failed"``; the caller decides how to report an incomplete model.
    """
    index = load_index() if index is None else index
    entry = _entry(name, index)
    root = model_dir(name, index)
    opener = _open_url if opener is None else opener
    base = f"https://huggingface.co/{index['repo']}/resolve/{index['revision']}/{name}/"
    records: list[FetchRecord] = []
    for rel, (sha, size) in sorted(entry["files"].items()):
        target = root / rel
        if target.is_file() and target.stat().st_size == size and (not verify_present or _sha256(target) == sha):
            records.append(FetchRecord(name, rel, "present", size))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        digest = hashlib.sha256()
        try:
            with partial.open("wb") as handle:
                for chunk in opener(base + rel):
                    handle.write(chunk)
                    digest.update(chunk)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            partial.unlink(missing_ok=True)
            records.append(FetchRecord(name, rel, "failed", size, f"download failed: {exc}"))
            continue
        if digest.hexdigest() != sha:
            partial.unlink(missing_ok=True)
            records.append(FetchRecord(name, rel, "failed", size, "SHA-256 does not match the bundled index"))
            continue
        os.replace(partial, target)
        records.append(FetchRecord(name, rel, "downloaded", size))
    return records


def resolve_published_checkpoint(selection: str, index: dict[str, Any] | None = None) -> Path:
    """Path of a downloaded published checkpoint for ``hf:<model>`` (or the bare model name).

    Raises :class:`PublishedModelError` when the model is unknown or not completely downloaded;
    the message gives the fetch command. Nothing is downloaded here.
    """
    index = load_index() if index is None else index
    name = selection[len(HF_PREFIX):] if selection.startswith(HF_PREFIX) else selection
    status = model_status(name, index)
    if not status["downloaded"]:
        raise PublishedModelError(
            f"published model {name!r} is not in the cache ({status['n_present']}/{status['n_files']} files at "
            f"{status['path']}). Fetch it once, on a machine with network access: karml env --fetch {name}"
        )
    return Path(status["checkpoint"])


def published_models_report() -> dict[str, Any]:
    """Repository, pinned revision, cache folder and the state of every model (no network)."""
    index = load_index()
    models = [model_status(name, index) for name in index["models"]]
    return {
        "repo": index["repo"],
        "url": f"https://huggingface.co/{index['repo']}",
        "revision": index["revision"],
        "manifest_created": index["manifest_created"],
        "cache": str(cache_root()),
        "n_models": len(models),
        "n_downloaded": sum(m["downloaded"] for m in models),
        "models": models,
    }
