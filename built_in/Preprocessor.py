import numpy as np
import cv2


class Preprocessor:
    """
    Built-in preprocessing using OpenCV:
      - automatic vertical crop (remove side black bars)
      - horizontal smoothing via 1D blur
    """

    def __init__(self, frames: list[np.ndarray]):
        self.frames = frames

    def auto_crop(self, threshold: float = 0.02) -> None:
        """
        Remove vertical black bars using column brightness.
        """
        frame = self.frames[0]
        col_mean = frame.mean(axis=0)
        mask = col_mean > threshold

        left = int(np.argmax(mask))
        right = int(len(mask) - np.argmax(mask[::-1]))
        if left >= right:
            # fallback: do not crop
            print("[Preprocessor] Auto crop failed, keeping full width.")
            return

        print(f"[Preprocessor] Cropping columns from {left} to {right}")
        self.frames = [f[:, left:right] for f in self.frames]
        print(f"[Preprocessor] Cropped frame shape: {self.frames[0].shape}")

    def horizontal_smooth(self, ksize: int = 5) -> None:
        """
        Fast 1D horizontal smoothing using OpenCV filter2D.
        """
        if ksize <= 1:
            return

        kernel = np.ones((1, ksize), np.float32) / ksize

        smoothed = []
        for f in self.frames:
            # filter2D keeps same size, border handling via BORDER_REPLICATE
            s = cv2.filter2D(f, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            smoothed.append(s.astype(np.float32))

        self.frames = smoothed
        print("[Preprocessor] Applied horizontal smoothing.")
