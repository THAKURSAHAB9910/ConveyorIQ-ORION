"""Timestamp-preserving video acquisition with bounded queues and camera recovery."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Iterator, Optional
import cv2
import numpy as np

from .config import CameraConfig
from .types import FramePacket

logger = logging.getLogger(__name__)


class VideoAcquisition:
    """Acquires frames from video files, RTSP streams, or USB cameras with real timestamps."""

    def __init__(self, config: CameraConfig, source_id: str = "cam_0") -> None:
        self.config = config
        self.source_id = source_id
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_live = isinstance(config.source, int) or (
            isinstance(config.source, str) and config.source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        self._stop_event = threading.Event()
        self._queue: queue.Queue[Optional[FramePacket]] = queue.Queue(maxsize=config.queue_size)
        self._thread: Optional[threading.Thread] = None
        self._frame_idx = 0
        self._last_ts: Optional[float] = None
        self.dropped_frames_total = 0
        self.reconnect_count = 0

    def open(self) -> bool:
        src = self.config.source
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            return False
        if self.config.width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        if self.config.height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        return True

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _read_single(self) -> Optional[FramePacket]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        if self._is_live:
            ts = time.perf_counter()
            ts_src = "monotonic"
        else:
            pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            # Some containers emit 0.0 on every frame or non-monotonic jumps; validate against last_ts
            if pos_ms > 0.0 and (self._last_ts is None or (pos_ms * 1e-3) > self._last_ts + 1e-5):
                ts = pos_ms * 1e-3
                ts_src = "pts_msec"
            elif self._frame_idx == 0 and pos_ms >= 0.0:
                ts = pos_ms * 1e-3
                ts_src = "pts_msec"
            else:
                fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or self.config.nominal_fps
                fps = fps if 1.0 <= fps <= 240.0 else self.config.nominal_fps
                ts = (self._last_ts or 0.0) + (1.0 / fps)
                ts_src = "fps_fallback"

        dt = 0.0 if self._last_ts is None else max(ts - self._last_ts, 0.0)
        self._last_ts = ts
        pkt = FramePacket(
            frame_index=self._frame_idx,
            image=frame,
            timestamp_s=ts,
            dt_s=dt,
            source_id=self.source_id,
            timestamp_source=ts_src,
        )
        self._frame_idx += 1
        return pkt

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            pkt = self._read_single()
            if pkt is None:
                if self._is_live:
                    logger.warning("Camera interruption on %s; attempting reconnect.", self.config.source)
                    if self._cap is not None:
                        self._cap.release()
                    time.sleep(0.5)
                    if self.open():
                        self.reconnect_count += 1
                        continue
                self._queue.put(None)
                break

            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped_frames_total += 1
                except queue.Empty:
                    pass
            self._queue.put(pkt)

    def frames(self) -> Iterator[FramePacket]:
        """Yield FramePackets either asynchronously (live bounded queue) or synchronously (replay)."""
        if self._cap is None and not self.open():
            raise RuntimeError(f"Failed to open video source: {self.config.source}")

        if self.config.use_async_capture:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            while not self._stop_event.is_set():
                pkt = self._queue.get()
                if pkt is None:
                    break
                yield pkt
        else:
            while not self._stop_event.is_set():
                pkt = self._read_single()
                if pkt is None:
                    break
                yield pkt
