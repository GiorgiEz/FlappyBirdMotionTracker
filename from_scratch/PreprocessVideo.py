# from_scratch/PreprocessVideo.py
import numpy as np


class PreprocessVideo:
    def __init__(self, frames):
        self.frames = frames

    def auto_crop_frame(self, threshold=0.02):
        """
        Automatically crop vertical black bars based on column brightness.
        frame: 2D grayscale image in [0,1]
        threshold: column mean below this → considered black
        Returns: cropped_frame, left_index, right_index
        """
        frame = self.frames[0]
        col_mean = frame.mean(axis=0)  # average intensity for each column

        mask = col_mean > threshold  # True where column is not black

        # First and last non-black columns
        left = np.argmax(mask)
        right = len(mask) - np.argmax(mask[::-1])

        cropped_sample = frame[:, left:right]

        print(f"Cropping columns from {left} to {right}")
        print("Cropped sample shape:", cropped_sample.shape)

        self.frames = [f[:, left:right] for f in self.frames]

    def smooth_frames_horizontal(self, kernel_size: int = 5):
        """
        Apply fast horizontal smoothing to all frames in self.frames.
        """
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")

        radius = kernel_size // 2
        new_frames = []

        for frame in self.frames:
            padded = np.pad(frame, ((0, 0), (radius, radius)), mode='edge')
            cumsum = np.cumsum(padded, axis=1)
            window_sum = cumsum[:, kernel_size:] - cumsum[:, :-kernel_size]
            smoothed = (window_sum / kernel_size).astype(np.float32)

            new_frames.append(smoothed)

        self.frames = new_frames
