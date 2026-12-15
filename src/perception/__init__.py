"""Camera capture and NCNN object detection."""

from .camera import FramePacket, LatestFrameGrabber
from .detector import Detection, PersonDetector

__all__ = ["Detection", "FramePacket", "LatestFrameGrabber", "PersonDetector"]
