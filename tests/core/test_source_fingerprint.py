from pathlib import Path

from avito_ranker.core.source_fingerprint import source_fingerprint


def test_source_fingerprint_tracks_python_file_names_and_contents(tmp_path: Path) -> None:
    path = tmp_path / "module.py"
    path.write_text("x = 1\n")
    initial = source_fingerprint(tmp_path)
    (tmp_path / "ignored.txt").write_text("no effect")
    assert source_fingerprint(tmp_path) == initial
    path.write_text("x = 2\n")
    assert source_fingerprint(tmp_path) != initial
    path.write_text("x = 1\n")
    path.rename(tmp_path / "other.py")
    assert source_fingerprint(tmp_path) != initial
