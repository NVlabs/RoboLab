# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LeRobot export pairs every episode with its viewport video, with one env or several."""

import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from robolab.core.export.lerobot_exporter import LeRobotExporter

INSTRUCTION = "Pick up the banana."


def write_run(task_dir: Path, run_idx: int, num_envs: int) -> None:
    """Lay out one run with the file names run_episode() and the recorder use."""
    cleaned = re.sub(r"[^\w\s]", "", INSTRUCTION).replace(" ", "_")
    with h5py.File(task_dir / f"run_{run_idx}.hdf5", "w") as f:
        for env_id in range(num_envs):
            demo = f.create_group(f"data/demo_{env_id}")
            demo.attrs["num_samples"] = 3
            demo.create_dataset("actions", data=np.zeros((3, 8), dtype=np.float32))
    for env_id in range(num_envs):
        suffix = f"_{run_idx}_env{env_id}" if num_envs > 1 else f"_{run_idx}"
        (task_dir / f"{cleaned}{suffix}.mp4").touch()
        (task_dir / f"{cleaned}{suffix}_viewport.mp4").touch()


@pytest.mark.parametrize(
    ("num_envs", "expected"),
    [
        (1, ["Pick_up_the_banana_1_viewport.mp4", "Pick_up_the_banana_11_viewport.mp4"]),
        (
            2,
            [
                "Pick_up_the_banana_1_env0_viewport.mp4",
                "Pick_up_the_banana_1_env1_viewport.mp4",
                "Pick_up_the_banana_11_env0_viewport.mp4",
                "Pick_up_the_banana_11_env1_viewport.mp4",
            ],
        ),
    ],
)
def test_each_episode_is_paired_with_its_viewport_video(tmp_path, num_envs, expected):
    task_dir = tmp_path / "BananaInBowlTask"
    task_dir.mkdir()
    for run_idx in (1, 11):
        write_run(task_dir, run_idx, num_envs)

    exporter = LeRobotExporter(str(tmp_path), str(tmp_path / "lerobot"))
    for hdf5_path in exporter._find_hdf5_files():
        exporter._process_hdf5_file(hdf5_path)

    videos = {episode_idx: Path(path).name for _, path, episode_idx in exporter._video_files}
    assert videos == dict(enumerate(expected))
