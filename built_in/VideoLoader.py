import cv2
import numpy as np


class VideoLoader:
    """
    Load a video and convert all frames to grayscale (float32 in [0, 1]).
    Uses OpenCV's built-in conversion instead of manual formulas.
    """

    def __init__(self, path: str):
        self.path = path
        self.frames: list[np.ndarray] = []
        self.fps: float | None = None

    def load_gray(self) -> None:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")

        self.fps = cap.get(cv2.CAP_PROP_FPS)

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = gray.astype(np.float32) / 255.0
            frames.append(gray)

        cap.release()

        if len(frames) == 0:
            raise RuntimeError("No frames read from video")

        self.frames = frames

        print(f"[VideoLoader] Loaded {len(self.frames)} frames at {self.fps:.2f} FPS")
        print(f"[VideoLoader] Frame shape: {self.frames[0].shape}")
