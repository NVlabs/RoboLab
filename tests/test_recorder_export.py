# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression test for HDF5 export of non-tensor recorder leaves.

On the IsaacSim 5.1 / IsaacLab 2.3 stack some ``initial_state`` leaves arrive as
Python lists (or lists of tensors) instead of a single stacked tensor. The
streaming exporter used to call ``value.cpu()`` unconditionally, so export
crashed with ``AttributeError: 'list' object has no attribute 'cpu'`` during the
per-env reset export of a policy-driven eval (never hit by the no-policy runner,
which is why the suite missed it). ``_append_to_dataset`` must coerce such
leaves and still write correct data.
"""

import h5py
import numpy as np
import pytest
import torch
from isaaclab.utils.datasets import EpisodeData

from robolab.core.logging.streaming_hdf5_handler import StreamingHDF5DatasetFileHandler as Handler


def test_append_to_dataset_coerces_nontensor_leaves(tmp_path):
    path = tmp_path / "episode.hdf5"
    # Nested dict mirroring initial_state/<group>/<entity>/<field>, mixing a
    # normal tensor leaf, a plain Python list leaf, and a list-of-tensors leaf.
    value = {
        "articulation": {"robot": {"joint_position": torch.zeros(1, 7)}},
        "rigid_object": {"banana": {"root_pose": [[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]]}},
        "cameras": {"wrist": {"position": [torch.tensor([1.0, 2.0, 3.0])]}},
    }

    with h5py.File(path, "w") as f:
        group = f.create_group("demo_0")
        Handler._append_to_dataset(group, "initial_state", value, {})

    with h5py.File(path, "r") as f:
        assert f["demo_0/initial_state/articulation/robot/joint_position"].shape == (1, 7)
        rp = f["demo_0/initial_state/rigid_object/banana/root_pose"][()]
        assert rp.shape == (1, 7)
        np.testing.assert_allclose(rp[0, :3], [0.1, 0.2, 0.3], rtol=1e-5)
        pos = f["demo_0/initial_state/cameras/wrist/position"][()]
        assert pos.shape == (1, 3)
        np.testing.assert_allclose(pos[0], [1.0, 2.0, 3.0], rtol=1e-5)


@pytest.mark.parametrize("second_finalized", [True, False])
def test_resumed_recording_counts_replaced_demo_once(tmp_path, second_finalized):
    path = tmp_path / "recording.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        for index, length in enumerate((3, 5)):
            demo = data.create_group(f"demo_{index}")
            demo.create_dataset("actions", shape=(length, 7), dtype=np.float32)
            demo.attrs["num_samples"] = length
        data.attrs["total"] = 8 if second_finalized else 3

    handler = Handler()
    handler.create(str(path), gpu_info={})
    episode = EpisodeData()
    episode.data = {"actions": torch.zeros(2, 7)}
    handler.append_data(episode, episode_index=1)
    handler.end_episode(episode_index=1)
    handler.close()

    with h5py.File(path, "r") as f:
        assert f["data/demo_0/actions"].shape == (3, 7)
        assert f["data/demo_1/actions"].shape == (2, 7)
        assert f["data"].attrs["total"] == 5
