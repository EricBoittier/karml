"""Published models on the Hugging Face Hub: index, verified download, cache and resolution. No network."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from karml.cli import env as env_cli
from karml.models import published
from karml.models.published import PublishedModelError, fetch_model, load_index, model_status, resolve_published_checkpoint


@pytest.fixture
def tiny_index(tmp_path: Path, monkeypatch) -> dict:
    """A two-model index with real hashes of made-up contents, and an empty cache."""
    monkeypatch.setenv("KARML_MODELS_CACHE", str(tmp_path / "cache"))
    contents = {
        "mol_a/a_best.json": b'{"params": {}, "config": {}}',
        "mol_a/config.yaml": b"features: 32\n",
        "mol_a/orbax/epoch-7/manifest.ocdbt": b"\x00\x01",
        "mol_b/orbax/epoch-3/manifest.ocdbt": b"\x02",
    }

    def files(model: str) -> dict:
        return {k[len(model) + 1:]: [hashlib.sha256(v).hexdigest(), len(v)] for k, v in contents.items() if k.startswith(model + "/")}

    index = {
        "repo": "someone/some-models",
        "revision": "abc123",
        "manifest_created": "2026-01-01",
        "models": {
            "mol_a": {"title": "A", "family": "F", "format": "portable JSON + Orbax epoch", "epoch": 7,
                      "entry_points": ["a_best.json", "orbax/epoch-7", "config.yaml"], "files": files("mol_a")},
            "mol_b": {"title": "B", "family": "F", "format": "Orbax epoch", "epoch": 3,
                      "entry_points": ["orbax/epoch-3", "config.yaml"], "files": files("mol_b")},
        },
    }
    index["_contents"] = contents
    return index


def serve(index: dict, corrupt: str | None = None, fail: str | None = None):
    urls: list[str] = []

    def opener(url: str):
        urls.append(url)
        rel = url.split("/resolve/abc123/", 1)[1]
        if fail and rel.endswith(fail):
            raise OSError("connection reset")
        data = index["_contents"][rel]
        yield (b"tampered" if corrupt and rel.endswith(corrupt) else data)

    opener.urls = urls
    return opener


def test_bundled_index_is_complete_and_pinned():
    index = load_index()
    assert index["repo"].count("/") == 1 and len(index["revision"]) == 40        # a commit, not a moving branch
    assert {"dcm_student", "acetone_student"} <= set(index["models"])
    for name, entry in index["models"].items():
        assert entry["files"], name
        assert all(len(sha) == 64 and size >= 0 for sha, size in entry["files"].values())
        assert published._checkpoint_path(name, entry, Path("/c")).is_relative_to("/c")


def test_fetch_verifies_then_resolves_and_is_idempotent(tiny_index: dict):
    with pytest.raises(PublishedModelError, match="karml env --fetch mol_a"):
        resolve_published_checkpoint("hf:mol_a", tiny_index)
    opener = serve(tiny_index)
    records = fetch_model("mol_a", index=tiny_index, opener=opener)
    assert [r.action for r in records] == ["downloaded"] * 3
    assert opener.urls[0] == "https://huggingface.co/someone/some-models/resolve/abc123/mol_a/a_best.json"
    path = resolve_published_checkpoint("hf:mol_a", tiny_index)
    assert path.name == "a_best.json" and path.read_bytes() == tiny_index["_contents"]["mol_a/a_best.json"]
    assert "abc123" in path.parts                                                   # the revision is part of the cache path
    assert [r.action for r in fetch_model("mol_a", index=tiny_index, opener=serve(tiny_index, fail="json"))] == ["present"] * 3
    # a model without a portable JSON resolves to its Orbax epoch folder
    fetch_model("mol_b", index=tiny_index, opener=serve(tiny_index))
    assert resolve_published_checkpoint("mol_b", tiny_index).name == "epoch-3"


def test_corrupt_or_failed_downloads_leave_no_file_and_are_reported(tiny_index: dict):
    records = fetch_model("mol_a", index=tiny_index, opener=serve(tiny_index, corrupt="a_best.json", fail="config.yaml"))
    by_file = {r.file: r for r in records}
    assert by_file["a_best.json"].action == "failed" and "SHA-256" in by_file["a_best.json"].detail
    assert by_file["config.yaml"].action == "failed" and "connection reset" in by_file["config.yaml"].detail
    assert by_file["orbax/epoch-7/manifest.ocdbt"].action == "downloaded"
    root = published.model_dir("mol_a", tiny_index)
    assert not (root / "a_best.json").exists() and not list(root.rglob("*.part"))
    status = model_status("mol_a", tiny_index)
    assert not status["downloaded"] and status["n_present"] == 1
    with pytest.raises(PublishedModelError, match="1/3 files"):
        resolve_published_checkpoint("hf:mol_a", tiny_index)
    # a file altered after download is replaced on the next fetch
    fetch_model("mol_a", index=tiny_index, opener=serve(tiny_index))
    (root / "config.yaml").write_bytes(b"features: 99\n")
    again = {r.file: r.action for r in fetch_model("mol_a", index=tiny_index, opener=serve(tiny_index))}
    assert again["config.yaml"] == "downloaded" and again["a_best.json"] == "present"


def test_unknown_model_suggests_names(tiny_index: dict):
    with pytest.raises(PublishedModelError, match="Did you mean: mol_a"):
        fetch_model("mol_aa", index=tiny_index, opener=serve(tiny_index))


def test_env_reports_published_models_and_fetch_exit_codes(tiny_index: dict, monkeypatch, capsys):
    monkeypatch.setattr(published, "load_index", lambda: tiny_index)
    monkeypatch.setattr(published, "_open_url", serve(tiny_index, fail="mol_b/orbax/epoch-3/manifest.ocdbt"))
    report = env_cli.collect_env_report()["published_models"]
    assert (report["repo"], report["n_models"], report["n_downloaded"]) == ("someone/some-models", 2, 0)
    assert env_cli.main(["--fetch", "mol_a", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fetch"][0] == {"model": "mol_a", "status": "ok", "downloaded": 3, "present": 0, "failed": []}
    assert out["published_models"]["n_downloaded"] == 1
    # one model fails, one is unknown: both are reported and the exit code is nonzero
    assert env_cli.main(["--fetch", "mol_b", "--fetch", "nope", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert [f["status"] for f in out["fetch"]] == ["incomplete", "error"] and out["n_failed"] == 2
    assert env_cli.main(["--models"]) == 0
    listing = capsys.readouterr().out
    assert "[x] mol_a" in listing and "[ ] mol_b" in listing
    assert "hf:mol_a" in env_cli.render_env_report(env_cli.collect_env_report())


def test_checkpoint_argument_hf_prefix(tiny_index: dict, monkeypatch):
    from karml.cli.base import resolve_checkpoint_paths

    monkeypatch.setattr(published, "load_index", lambda: tiny_index)
    with pytest.raises(SystemExit, match="karml env --fetch mol_a"):
        resolve_checkpoint_paths("hf:mol_a")
    fetch_model("mol_a", index=tiny_index, opener=serve(tiny_index))
    _base, epoch = resolve_checkpoint_paths("hf:mol_a")
    assert Path(epoch).name == "a_best.json" or Path(_base).name == "a_best.json" or "mol_a" in str(epoch)
