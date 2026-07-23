from __future__ import annotations

from scripts.download_paper_data import _checksum


def test_nemar_git_blob_checksum(tmp_path):
    path = tmp_path / "sidecar.tsv"
    path.write_bytes(b"hello\n")
    assert _checksum(path, "git") == "ce013625030ba8dba906f756967f9e9ca394464a"
