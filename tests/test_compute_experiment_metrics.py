# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""compute_experiment_metrics on the folder layout an evaluation leaves behind."""

import json

import h5py
import numpy as np
import pytest

from robolab.core.metrics import compute_episode_metrics, compute_experiment_metrics, load_demo_data

TASK = "BananaInBowlTask"
NUM_ENVS = 2
NUM_RUNS = 2
NUM_STEPS = 40
# Not the 15 Hz default, so the test can tell whether env_cfg.json was read.
SIM_DT = 0.005
DECIMATION = 4


def _write_run_output(root, *, with_env_cfg=True):
    """Write episode_results.jsonl, <task>/env_cfg.json and <task>/run_<run>.hdf5."""
    task_dir = root / TASK
    task_dir.mkdir()
    if with_env_cfg:
        (task_dir / "env_cfg.json").write_text(json.dumps({"sim": {"dt": SIM_DT}, "decimation": DECIMATION}))

    rng = np.random.default_rng(0)
    rows = []
    for run in range(NUM_RUNS):
        with h5py.File(task_dir / f"run_{run}.hdf5", "w") as f:
            for env_id in range(NUM_ENVS):
                demo = f.create_group(f"data/demo_{env_id}")
                demo.create_dataset("actions", data=rng.random((NUM_STEPS, 8), dtype=np.float32))
                robot = demo.create_group("states/articulation/robot")
                robot.create_dataset("joint_position", data=rng.random((NUM_STEPS, 9), dtype=np.float32))
                robot.create_dataset("joint_velocity", data=rng.random((NUM_STEPS, 9), dtype=np.float32))
                ee_pose = demo.create_group("ee_pose")
                ee_pose.create_dataset("position", data=np.cumsum(rng.normal(0, 0.01, (NUM_STEPS, 3)), axis=0))
                ee_pose.create_dataset("orientation", data=np.tile([1.0, 0.0, 0.0, 0.0], (NUM_STEPS, 1)))
                rows.append({
                    "env_name": TASK,
                    "run_name": f"{TASK}_{run}",
                    "run": run,
                    "episode": run * NUM_ENVS + env_id,
                    "env_id": env_id,
                    "success": bool(env_id),
                })
    with open(root / "episode_results.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def _expected_metrics(root, row, dt):
    data = load_demo_data(str(root / TASK / f"run_{row['run']}.hdf5"), f"demo_{row['env_id']}")
    return compute_episode_metrics(data, dt=dt)


def test_metrics_use_the_timestep_saved_next_to_the_hdf5(tmp_path) -> None:
    rows = _write_run_output(tmp_path)

    episodes = compute_experiment_metrics(str(tmp_path), verbose=False)

    assert [ep["episode"] for ep in episodes] == [row["episode"] for row in rows]
    for ep, row in zip(episodes, rows):
        assert ep["dt"] == pytest.approx(SIM_DT * DECIMATION)
        for name, value in _expected_metrics(tmp_path, row, SIM_DT * DECIMATION).items():
            assert ep[name] == pytest.approx(value), name

    saved = json.loads((tmp_path / "episode_metrics.json").read_text())
    assert [ep["episode"] for ep in saved] == [row["episode"] for row in rows]
    assert all("ee_sparc" in ep for ep in saved)


def test_metrics_fall_back_to_the_default_timestep_without_env_cfg(tmp_path) -> None:
    rows = _write_run_output(tmp_path, with_env_cfg=False)

    episodes = compute_experiment_metrics(str(tmp_path), verbose=False)

    for ep, row in zip(episodes, rows):
        assert ep["dt"] == pytest.approx(1.0 / 15.0)
        for name, value in _expected_metrics(tmp_path, row, 1.0 / 15.0).items():
            assert ep[name] == pytest.approx(value), name
