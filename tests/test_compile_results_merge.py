# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge mode of analysis/compile_results.py keeps everything inside the task folders."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "analysis" / "compile_results.py"


@pytest.fixture(scope="module")
def compile_results():
    spec = importlib.util.spec_from_file_location("compile_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_batch(root: Path, name: str, task: str, extra_files=()) -> Path:
    """Write one batch folder: episode_results.jsonl plus one task folder."""
    task_dir = root / name / task
    task_dir.mkdir(parents=True)
    (task_dir / "run_0.hdf5").write_bytes(b"hdf5")
    (task_dir / "log_0_env0.json").write_text("{}")
    for relative in extra_files:
        path = task_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    row = {"env_name": task, "episode": 0, "run": 0, "env_id": 0, "success": True}
    (root / name / "episode_results.jsonl").write_text(json.dumps(row) + "\n")
    return root / name


def _task_files(folder: Path) -> set[str]:
    """Relative paths of the files inside the task folders of a results folder."""
    return {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and path.parent != folder
    }


# The orchestrated runner writes <task>/orchestration/attempt-<id>/... next to the run files.
NESTED = (
    "orchestration/attempt-0123456789ab/summary.json",
    "orchestration/attempt-0123456789ab/controller/trace.json",
)


def test_merge_moves_task_subfolders_before_removing_sources(compile_results, tmp_path) -> None:
    batch_a = _make_batch(tmp_path, "batch_a", "BananaInBowlTask")
    batch_b = _make_batch(tmp_path, "batch_b", "MugOnShelfTask", extra_files=NESTED)
    expected = _task_files(batch_a) | _task_files(batch_b)
    assert len(expected) == 6

    merged = tmp_path / "merged"
    compile_results.merge_folders([batch_a, batch_b], merged)

    assert not batch_a.exists() and not batch_b.exists()
    assert _task_files(merged) == expected
    for relative in NESTED:
        assert (merged / "MugOnShelfTask" / relative).read_text() == relative
    rows = [json.loads(line) for line in (merged / "episode_results.jsonl").read_text().splitlines()]
    assert sorted(row["env_name"] for row in rows) == ["BananaInBowlTask", "MugOnShelfTask"]


def test_merge_with_keep_moves_task_subfolders_too(compile_results, tmp_path) -> None:
    batch_a = _make_batch(tmp_path, "batch_a", "BananaInBowlTask")
    batch_b = _make_batch(tmp_path, "batch_b", "MugOnShelfTask", extra_files=NESTED)
    expected = _task_files(batch_a) | _task_files(batch_b)

    merged = tmp_path / "merged"
    compile_results.merge_folders([batch_a, batch_b], merged, keep_sources=True)

    assert _task_files(merged) == expected
    assert (batch_a / "episode_results.jsonl").exists() and (batch_b / "episode_results.jsonl").exists()


def test_move_env_folder_merges_into_an_existing_task_subfolder(compile_results, tmp_path) -> None:
    source = _make_batch(tmp_path, "batch_b", "MugOnShelfTask", extra_files=NESTED)
    existing = tmp_path / "merged" / "MugOnShelfTask" / "orchestration" / "attempt-ffffffffffff"
    existing.mkdir(parents=True)
    (existing / "summary.json").write_text("kept")

    assert compile_results.move_env_folder("MugOnShelfTask", source, tmp_path / "merged")

    orchestration = tmp_path / "merged" / "MugOnShelfTask" / "orchestration"
    assert sorted(path.name for path in orchestration.iterdir()) == ["attempt-0123456789ab", "attempt-ffffffffffff"]
    assert (existing / "summary.json").read_text() == "kept"
    assert not (source / "MugOnShelfTask").exists()
