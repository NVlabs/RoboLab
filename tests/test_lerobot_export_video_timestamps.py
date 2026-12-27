# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode timestamps of the concatenated LeRobot video match the frames in the file."""

import shutil

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest

from robolab.core.export.lerobot_exporter import LeRobotExporter

FPS = 15
EPISODE_LENGTHS = (17, 23, 31)  # steps per run; each run has two envs
VIDEO_KEY = "observation.images.front"

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="the concatenated export needs ffmpeg and ffprobe",
)


def test_episode_timestamps_match_the_frames_of_the_concatenated_video(tmp_path):
    task_dir = tmp_path / "BananaInBowlTask"
    task_dir.mkdir()
    for run_idx, length in enumerate(EPISODE_LENGTHS):
        with h5py.File(task_dir / f"run_{run_idx}.hdf5", "w") as f:
            for env_id in range(2):
                demo = f.create_group(f"data/demo_{env_id}")
                demo.attrs["num_samples"] = length
                demo.create_dataset("actions", data=np.zeros((length, 8), dtype=np.float32))
        for env_id in range(2):
            writer = cv2.VideoWriter(
                str(task_dir / f"Pick_up_the_banana_{run_idx}_env{env_id}_viewport.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                FPS,
                (64, 48),
            )
            for step in range(length):
                # changing content, so the H.264 re-encode uses B-frames as it does on camera footage
                writer.write(np.full((48, 64, 3), 20 + (step * 37) % 200, dtype=np.uint8))
            writer.release()

    out_dir = LeRobotExporter(str(tmp_path), str(tmp_path / "lerobot"), fps=FPS).export()

    capture = cv2.VideoCapture(str(out_dir / "videos" / VIDEO_KEY / "chunk-000" / "file-000.mp4"))
    frame_times = []
    while capture.grab():
        frame_times.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    capture.release()

    episodes = pq.read_table(out_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    assert len(frame_times) == sum(episode["length"] for episode in episodes)

    first_frame = 0
    for episode in episodes:
        start = episode[f"videos/{VIDEO_KEY}/from_timestamp"]
        for i in range(episode["length"]):
            # LeRobot looks up frame i of an episode at from_timestamp + i / fps, within 1e-4 s.
            assert frame_times[first_frame + i] == pytest.approx(start + i / FPS, abs=1e-4)
        first_frame += episode["length"]
