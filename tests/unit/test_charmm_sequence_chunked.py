"""READ SEQUENCE in chunks: one call with more than ~1000 residues is truncated by CHARMM."""

from __future__ import annotations

import inspect

from karml.interfaces.pycharmmInterface.charmm_sequence import DEFAULT_CHUNK, read_sequence_chunked


class _TruncatingRead:
    """Stands in for pycharmm.read: keeps at most ``limit`` residues of any single call, as CHARMM does."""

    def __init__(self, limit: int = 1000) -> None:
        self.limit = limit
        self.residues: list[str] = []
        self.calls = 0

    def sequence_string(self, text: str) -> None:
        self.calls += 1
        self.residues.extend(text.split()[: self.limit])


def test_chunked_sequence_is_complete_where_one_call_is_not() -> None:
    names = ["AMM1"] * 2048
    one = _TruncatingRead()
    one.sequence_string(" ".join(names))
    assert len(one.residues) == 1000
    chunked = _TruncatingRead()
    read_sequence_chunked(chunked, names)
    assert chunked.residues == names
    assert chunked.calls == -(-2048 // DEFAULT_CHUNK)
    as_text = _TruncatingRead()
    read_sequence_chunked(as_text, " ".join(names))
    assert as_text.residues == names


def test_long_sequence_builders_use_the_chunked_reader() -> None:
    from karml.cli.run.md_pbc_suite import composition
    from karml.interfaces import crystal_charmm

    assert "read_sequence_chunked" in inspect.getsource(crystal_charmm.write_crystal_charmm_topology)
    assert inspect.getsource(composition).count("read_sequence_chunked(read, sequence)") == 2
