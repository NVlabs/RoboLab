# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for optional SpatialRT camera backend integration."""

import types
from unittest import mock

import pytest

from robolab.core.sensors.spatialrt_backend import (
    attach_spatialrt_cameras,
    strip_rtx_cameras_from_env_cfg,
)


def test_missing_spatialrt_raises_clear_error():
    with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError):
        with pytest.raises(ModuleNotFoundError, match="spatialrt"):
            strip_rtx_cameras_from_env_cfg(object())


def test_strip_and_attach_delegates_to_spatialrt():
    calls = {}
    stub = types.SimpleNamespace(
        strip_rtx_cameras_from_env_cfg=lambda cfg: {"wrist_cam": {"source": cfg}},
        attach_spatialrt_to_robolab_env=lambda env, cams, **kw: calls.update(
            {"env": env, "cams": cams, "kw": kw}
        )
        or "rig_ok",
    )
    dummy_cfg = types.SimpleNamespace(name="BananaInBowl")
    dummy_env = types.SimpleNamespace(unwrapped="raw_env")

    cams = strip_rtx_cameras_from_env_cfg(dummy_cfg, spatialrt_module=stub)
    assert "wrist_cam" in cams

    rig = attach_spatialrt_cameras(
        dummy_env, cams, width=1280, height=720, capsule_path="lab.npz", spatialrt_module=stub
    )
    assert rig == "rig_ok"
    assert calls["env"] == "raw_env"
    assert calls["kw"] == {"width": 1280, "height": 720, "capsule_path": "lab.npz"}
