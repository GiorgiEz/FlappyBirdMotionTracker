# visualize_utils/Plotter.py

import os
import numpy as np
import matplotlib.pyplot as plt


class Plotter:
    """
    Shared visualization utilities for saving plots of trajectory statistics.
    Both implementations (from-scratch & built-in) will use this.
    """

    def __init__(self, save_root: str = "visualizations"):
        self.save_root = save_root

    def ensure_dir(self, subdir: str) -> str:
        """
        Create subdirectories under visualization root.
        """
        full = os.path.join(self.save_root, subdir)
        os.makedirs(full, exist_ok=True)
        return full

    def plot_stats(self, stats: dict, title_prefix: str, subfolder: str):
        """
        stats must contain:
           - speed
           - acceleration
           - jerk
           - jounce

        Saves to:
           visualizations/<subfolder>/<title>_stats.png
        """
        speed = np.asarray(stats["speed"])
        acc = np.asarray(stats["acceleration"])
        jerk = np.asarray(stats["jerk"])
        jounce = np.asarray(stats["jounce"])

        frames = np.arange(len(speed))
        save_dir = self.ensure_dir(subfolder)

        plt.figure(figsize=(12, 10))

        # Speed
        plt.subplot(4, 1, 1)
        plt.plot(frames, speed)
        plt.title(f"{title_prefix} Speed")
        plt.ylabel("px/s")
        plt.grid(True)

        # Acceleration
        plt.subplot(4, 1, 2)
        plt.plot(frames, acc, color="orange")
        plt.title(f"{title_prefix} Acceleration")
        plt.ylabel("px/s²")
        plt.grid(True)

        # Jerk
        plt.subplot(4, 1, 3)
        plt.plot(frames, jerk, color="green")
        plt.title(f"{title_prefix} Jerk")
        plt.ylabel("px/s³")
        plt.grid(True)

        # Jounce
        plt.subplot(4, 1, 4)
        plt.plot(frames, jounce, color="red")
        plt.title(f"{title_prefix} Jounce")
        plt.ylabel("px/s⁴")
        plt.xlabel("Frame")
        plt.grid(True)

        plt.tight_layout()

        save_path = os.path.join(
            save_dir,
            f"{title_prefix.replace(' ', '_')}_stats.png"
        )
        plt.savefig(save_path, dpi=150)
        plt.close()

        print(f"[Plotter] Saved: {save_path}")

        return save_path
