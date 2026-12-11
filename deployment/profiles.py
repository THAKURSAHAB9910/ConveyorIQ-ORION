"""Hardware deployment adapters (CPU, GPU, Edge) configuring runtime thread budgets and backends."""

from __future__ import annotations

import os
import cv2
from core.config import SystemConfig


def apply_deployment_profile(cfg: SystemConfig) -> dict[str, str | int]:
    """Configure thread counts and execution providers based on deployment_hardware profile."""
    threads = int(cfg.num_threads)
    if cfg.deployment_hardware == "edge":
        threads = min(threads, 2)
    if cfg.deployment_hardware in ("cpu", "edge"):
        cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "2")
    return {
        "hardware": cfg.deployment_hardware,
        "cv2_threads": cv2.getNumThreads(),
        "perception_backend": cfg.perception.backend,
    }
