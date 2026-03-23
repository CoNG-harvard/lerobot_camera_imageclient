from dataclasses import dataclass

from lerobot.cameras.configs import CameraConfig


@CameraConfig.register_subclass("imageclient")
@dataclass
class ImageClientCameraConfig(CameraConfig):
    """Configuration for an ImageClient-backed camera.

    Each instance represents one camera stream (head, left_wrist, or right_wrist)
    from a remote teleimager image server.
    """

    # Image server hostname / IP
    host: str = "192.168.1.232"

    # Port used by ZMQ_Requester to fetch camera configuration
    request_port: int = 60001

    # Which camera stream to use: 'head_camera', 'left_wrist_camera', or 'right_wrist_camera'
    camera_name: str = "right_wrist_camera"

    # Color mode of the output image (ImageClient returns BGR by default)
    # Set to "rgb" to auto-convert to RGB for LeRobot
    color_mode: str = "rgb"
