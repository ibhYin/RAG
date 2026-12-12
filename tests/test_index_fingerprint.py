import json
from pathlib import Path

from rag.index_fingerprint import (
    fingerprint_path,
    file_fingerprint,
    load_fingerprints,
    read_fingerprint_params,
    unchanged_paths,
    write_fingerprints,
)


def _write_file(directory: Path, name: str, content: str) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_fingerprint_path_lives_inside_persist_dir(tmp_path: Path) -> None:
    assert fingerprint_path(tmp_path) == tmp_path / "fingerprints.json"


def test_file_fingerprint_is_deterministic_and_content_keyed(tmp_path: Path) -> None:
    path = _write_file(tmp_path, "a.txt", "内容")
    other = _write_file(tmp_path, "b.txt", "内容")

    assert file_fingerprint(path, {"chunk_size": 800}) == file_fingerprint(
        other, {"chunk_size": 800}
    )

    path.write_text("改动", encoding="utf-8")
    assert file_fingerprint(path, {"chunk_size": 800}) != file_fingerprint(
        other, {"chunk_size": 800}
    )


def test_file_fingerprint_changes_with_params(tmp_path: Path) -> None:
    path = _write_file(tmp_path, "a.txt", "内容")

    assert file_fingerprint(path, {"chunk_size": 800}) != file_fingerprint(
        path, {"chunk_size": 500}
    )


def test_load_fingerprints_returns_empty_on_missing_or_broken_file(
    tmp_path: Path,
) -> None:
    assert load_fingerprints(tmp_path) == {}

    (tmp_path / "fingerprints.json").write_text("{broken", encoding="utf-8")
    assert load_fingerprints(tmp_path) == {}


def test_write_and_load_fingerprints_roundtrip(tmp_path: Path) -> None:
    records = {
        "raw/a.txt": {"content_sha256": "abc", "params": {"chunk_size": 800}}
    }

    write_fingerprints(tmp_path, records)

    assert load_fingerprints(tmp_path) == records


def test_read_fingerprint_params_from_existing_index(tmp_path: Path) -> None:
    records = {
        "raw/a.txt": {"content_sha256": "abc", "params": {"chunk_size": 800}}
    }
    write_fingerprints(tmp_path, records)

    assert read_fingerprint_params(tmp_path) == {"chunk_size": 800}
    assert read_fingerprint_params(tmp_path / "absent") == {}


def test_unchanged_paths_selects_only_matching_content_and_params(
    tmp_path: Path,
) -> None:
    same = _write_file(tmp_path, "same.txt", "一样")
    changed = _write_file(tmp_path, "changed.txt", "旧文本")
    new_file = _write_file(tmp_path, "new.txt", "新文件")

    stored = {
        str(same): {"content_sha256": "一样", "params": {"k": 1}},
        str(changed): {"content_sha256": "旧文本", "params": {"k": 1}},
    }
    current_params = {"k": 1}

    # changed.txt 的内容在磁盘上已变成「新文本」，与记录的 sha 不符。
    assert unchanged_paths(
        {str(same): "一样", str(changed): "新文本", str(new_file): "新文件"},
        stored,
        current_params,
    ) == {str(same)}

    # 参数变了：没有任何文件算未变更。
    assert unchanged_paths(
        {str(same): "一样", str(changed): "新文本"},
        stored,
        {"k": 2},
    ) == set()


def test_unchanged_paths_empty_inputs(tmp_path: Path) -> None:
    assert unchanged_paths({}, {}, {"k": 1}) == set()
