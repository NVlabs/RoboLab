# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""summarize_timestep_errors names the objects of wrong-object grabs."""

import json

from robolab.core.logging.results import summarize_timestep_errors
from robolab.core.task.status import StatusCode

TASK = "BananaInBowlTask"


def _event(step: int, code: StatusCode, info: str) -> dict:
    return {"step": step, "code": int(code), "name": code.name, "info": info, "score": 0.0}


def _write_episode(folder, run: int, wrong_objects: list[str]) -> dict:
    """Write the v2 event log of one episode and return its episode_results row."""
    events = [
        _event(5 + 10 * i, StatusCode.WRONG_OBJECT_GRABBED_FAILURE,
               f"Wrong object grabbed: '{obj}' (target objects: ['banana'])")
        for i, obj in enumerate(wrong_objects)
    ]
    events.append(_event(90, StatusCode.GRIPPER_HIT_TABLE, "Gripper hit table"))
    log = {"schema_version": 2, "dt": 1 / 15, "task": TASK, "env_id": 0, "run": run,
           "success": False, "final_step": 100, "events": events}
    (folder / f"log_{run}_env0.json").write_text(json.dumps(log))
    return {"env_name": TASK, "run": run, "episode": run, "env_id": 0, "success": False, "data_dir": str(folder)}


def test_single_episode_lists_the_wrong_objects(tmp_path, capsys) -> None:
    episode = _write_episode(tmp_path, 0, ["mug", "spoon", "mug"])

    summarize_timestep_errors([episode], indent="")

    assert capsys.readouterr().out.splitlines() == [
        " WRONG_OBJECT_GRABBED_FAILURE ('mug', 'spoon')",
        " GRIPPER_HIT_TABLE (1x)",
    ]


def test_several_episodes_count_the_episodes_per_wrong_object(tmp_path, capsys) -> None:
    episodes = [
        _write_episode(tmp_path, 0, ["mug"]),
        _write_episode(tmp_path, 1, ["mug", "spoon"]),
        _write_episode(tmp_path, 2, []),
    ]

    summarize_timestep_errors(episodes, indent="")

    assert capsys.readouterr().out.splitlines() == [
        " GRIPPER_HIT_TABLE (3x)",
        " WRONG_OBJECT_GRABBED_FAILURE ('mug' 2x, 'spoon' 1x)",
    ]
