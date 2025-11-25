# from_scratch/MotionDetection.py

import numpy as np


class MotionDetection:
    def __init__(self, frames):
        """
        frames: list of preprocessed (cropped + smoothed) grayscale frames
        """
        self.frames = frames
        self.diffs = []     # store difference images
        self.masks = []     # store binary masks

    def compute_difference(self, f_prev, f_curr):
        """
        Compute absolute difference between two frames.
        Returns float32 array in [0,1].
        """
        return np.abs(f_curr - f_prev)

    def threshold_mask(self, diff, threshold=0.04):
        """
        Convert difference image into binary motion mask.
        Returns uint8 array (0 or 1).
        """
        return (diff > threshold).astype(np.uint8)

    def generate_motion_masks(self, threshold=0.04):
        """
        Computes frame differences + thresholding for the entire video.
        Saves results internally.
        """
        num_frames = len(self.frames)

        for i in range(1, num_frames):
            f_prev = self.frames[i - 1]
            f_curr = self.frames[i]

            diff = self.compute_difference(f_prev, f_curr)
            mask = self.threshold_mask(diff, threshold)

            self.diffs.append(diff)
            self.masks.append(mask)

        print(f"Generated {len(self.masks)} motion masks.")
