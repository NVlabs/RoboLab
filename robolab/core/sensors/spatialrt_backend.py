# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional pure-CUDA SpatialRT camera sensor backend for headless non-RTX GPUs."""

from __future__ import annotations

import importlib
from typing import Any


def _load_spatialrt() -> Any:
    """Lazily imports the optional ``spatialrt`` package."""
    try:
        return importlib.import_module("spatialrt")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "SpatialRT camera backend requires the optional 'spatialrt' package. "
            "Install via: pip install git+https://github.com/xkqin/SpatialRT.git"
        ) from exc


def strip_rtx_cameras_from_env_cfg(env_cfg: Any, spatialrt_module: Any | None = None) -> dict[str, Any]:
    """Strips Omniverse RTX camera spawners from ``env_cfg`` before ``gym.make()``.

    Allows RoboLab visual tasks to boot headless without ``--enable_cameras`` on
    RT-core-free datacenter GPUs (``A100``, ``A800``, ``H100``, ``H800``) while
    preserving camera intrinsics and mount extrinsics for SpatialRT attachment.
    """
    srt = spatialrt_module if spatialrt_module is not None else _load_spatialrt()
    return srt.strip_rtx_cameras_from_env_cfg(env_cfg)


def attach_spatialrt_cameras(
    env: Any,
    extracted_cams: dict[str, Any],
    width: int = 128,
    height: int = 128,
    capsule_path: str | None = None,
    spatialrt_module: Any | None = None,
) -> Any:
    """Attaches SpatialRT ``SplitSpace`` pure-CUDA RGB-D sensors to a live RoboLab env.

    Extracts articulated robot and object meshes from the active OpenUSD stage and
    populates ``env.scene.sensors[cam_name].data.output`` in-place on every step.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Camera resolution must be positive, got ({width}, {height}).")
    srt = spatialrt_module if spatialrt_module is not None else _load_spatialrt()
    target_env = getattr(env, "unwrapped", env)
    kwargs: dict[str, Any] = {"width": width, "height": height}
    if capsule_path is not None:
        kwargs["capsule_path"] = capsule_path
    return srt.attach_spatialrt_to_robolab_env(target_env, extracted_cams, **kwargs)
