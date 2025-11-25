import cv2
import numpy as np


class MotionDetector:
    """
    Motion detection using OpenCV's BackgroundSubtractorMOG2.
    Produces binary masks (0/1) for each frame.
    """

    def __init__(self, frames: list[np.ndarray]):
        self.frames = frames
        self.masks: list[np.ndarray] = []

    def compute(self, thresh: int = 50) -> None:
        # Built-in background subtractor
        subtractor = cv2.createBackgroundSubtractorMOG2(
            history=50,
            varThreshold=16,
            detectShadows=False
        )

        masks = []
        for f in self.frames:
            # MOG2 expects uint8
            fg = subtractor.apply((f * 255).astype("uint8"))

            # Threshold to binary mask
            _, binary = cv2.threshold(fg, thresh, 255, cv2.THRESH_BINARY)
            binary = (binary > 0).astype(np.uint8)
            masks.append(binary)

        self.masks = masks
        print(f"[MotionDetector] Generated {len(self.masks)} motion masks.")
