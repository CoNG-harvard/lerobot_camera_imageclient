"""
LeRobot Camera plugin wrapping teleimager's ImageClient.

Each ImageClientCamera instance represents a single camera stream
(head_camera, left_wrist_camera, or right_wrist_camera) from a remote
teleimager image server.  Multiple ImageClientCamera instances sharing the
same (host, request_port) will reuse the same underlying ImageClient
singleton so only one ZMQ connection is made per server.
"""

import logging
import threading
import time
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.cameras.camera import Camera

from .config_imageclient_camera import ImageClientCameraConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared ImageClient pool  (one per (host, request_port) pair)
# ---------------------------------------------------------------------------
_client_pool: dict[tuple[str, int], Any] = {}
_client_refcount: dict[tuple[str, int], int] = {}
_pool_lock = threading.Lock()


def _get_shared_client(host: str, request_port: int):
    """Return a shared ImageClient, creating one if needed."""
    from teleimager.image_client import ImageClient

    key = (host, request_port)
    with _pool_lock:
        if key not in _client_pool:
            logger.info(f"Creating shared ImageClient for {host}:{request_port}")
            _client_pool[key] = ImageClient(host=host, request_port=request_port)
            _client_refcount[key] = 0
        _client_refcount[key] += 1
        return _client_pool[key]


def _release_shared_client(host: str, request_port: int):
    """Decrement the ref-count; close the client when it reaches zero."""
    key = (host, request_port)
    with _pool_lock:
        if key not in _client_refcount:
            return
        _client_refcount[key] -= 1
        if _client_refcount[key] <= 0:
            try:
                _client_pool[key].close()
            except Exception as e:
                logger.warning(f"Error closing shared ImageClient {key}: {e}")
            del _client_pool[key]
            del _client_refcount[key]
            logger.info(f"Shared ImageClient for {host}:{request_port} closed.")


# ---------------------------------------------------------------------------
# Camera name -> ImageClient method mapping
# ---------------------------------------------------------------------------
_FRAME_GETTERS = {
    "head_camera": "get_head_frame",
    "left_wrist_camera": "get_left_wrist_frame",
    "right_wrist_camera": "get_right_wrist_frame",
}


class ImageClientCamera(Camera):
    """LeRobot-compatible camera backed by teleimager's ImageClient."""

    def __init__(self, config: ImageClientCameraConfig):
        super().__init__(config)
        self.config = config
        self._client = None
        self._connected = False
        self._last_frame: NDArray | None = None
        self._last_frame_time: float = 0.0

        if config.camera_name not in _FRAME_GETTERS:
            raise ValueError(
                f"Unknown camera_name '{config.camera_name}'. "
                f"Must be one of: {list(_FRAME_GETTERS.keys())}"
            )

    # ------------------------------------------------------------------
    # Camera interface
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """ImageClient cameras are remote — discovery is not supported."""
        return []

    def connect(self, warmup: bool = True) -> None:
        if self._connected:
            logger.warning("ImageClientCamera is already connected.")
            return

        self._client = _get_shared_client(self.config.host, self.config.request_port)

        # Resolve actual dimensions from the server config if not set
        cam_cfg = self._client.get_cam_config().get(self.config.camera_name, {})
        img_shape = cam_cfg.get("image_shape")  # [height, width] or [height, width, channels]
        if img_shape:
            if self.height is None:
                self.height = img_shape[0]
            if self.width is None:
                self.width = img_shape[1]

        self._connected = True
        logger.info(
            f"ImageClientCamera connected: {self.config.camera_name} "
            f"@ {self.config.host} ({self.width}x{self.height})"
        )

        if warmup:
            # Capture a warmup frame to ensure the stream is ready
            try:
                self.read()
            except Exception:
                pass

    def read(self) -> NDArray[Any]:
        if not self._connected or self._client is None:
            raise RuntimeError("ImageClientCamera is not connected.")

        getter = getattr(self._client, _FRAME_GETTERS[self.config.camera_name])
        img, _fps = getter()

        if img is None:
            # Return black frame if no image available
            h = self.height or 480
            w = self.width or 640
            img = np.zeros((h, w, 3), dtype=np.uint8)
        elif self.config.color_mode == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        self._last_frame = img
        self._last_frame_time = time.monotonic()
        return img

    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        # ImageClient's subscriber already buffers the latest frame
        # internally via TripleRingBuffer, so read() is effectively non-blocking.
        return self.read()

    def read_latest(self, max_age_ms: int = 1000) -> NDArray[Any]:
        return self.read()

    def disconnect(self) -> None:
        if not self._connected:
            return

        _release_shared_client(self.config.host, self.config.request_port)
        self._client = None
        self._connected = False
        self._last_frame = None
        logger.info(f"ImageClientCamera disconnected: {self.config.camera_name}")
