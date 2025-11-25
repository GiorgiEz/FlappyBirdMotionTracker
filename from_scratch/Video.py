# from_scratch/Video.py

import cv2
import numpy as np


class Video:
    def __init__(self, path, frames):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        self.frames = frames

        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")

    def get_fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS)

    def convert_to_grayscale(self):
        while True:
            ret, frame_bgr = self.cap.read()
            if not ret:
                break

            # frame_bgr: H x W x 3, BGR uint8 in [0,255]
            # Convert to grayscale manually (no cvtColor to keep logic explicit)
            b = frame_bgr[:, :, 0].astype(np.float32)
            g = frame_bgr[:, :, 1].astype(np.float32)
            r = frame_bgr[:, :, 2].astype(np.float32)

            # Standard luminance weights
            gray = 0.114 * b + 0.587 * g + 0.299 * r  # shape (H, W), float32

            gray /= 255.0  # Normalize to [0,1]
            self.frames.append(gray)

        self.cap.release()

        if not self.frames:
            raise RuntimeError("No frames read from video")

        print("Original frame shape:", self.frames[0].shape)
