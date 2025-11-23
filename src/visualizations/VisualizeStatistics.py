import matplotlib.pyplot as plt
import numpy as np


class VisualizeStatistics:
    def __init__(self, object_stats):
        self.object_stats = object_stats

    def plot_trajectory_stats(self, title_prefix="Bird"):
        """ plots speed, acceleration, jerk, jounce over frames."""

        speed = self.object_stats["speed"]
        acc = self.object_stats["acceleration"]
        jerk = self.object_stats["jerk"]
        jounce = self.object_stats["jounce"]

        frames = np.arange(len(speed))

        plt.figure(figsize=(12, 10))

        # --- Speed ---
        plt.subplot(4, 1, 1)
        plt.plot(frames, speed, label="Speed (px/s)")
        plt.title(f"{title_prefix} Speed")
        plt.ylabel("px/s")
        plt.grid(True)

        # --- Acceleration ---
        plt.subplot(4, 1, 2)
        plt.plot(frames, acc, label="Acceleration", color="orange")
        plt.title(f"{title_prefix} Acceleration")
        plt.ylabel("px/s²")
        plt.grid(True)

        # --- Jerk ---
        plt.subplot(4, 1, 3)
        plt.plot(frames, jerk, label="Jerk", color="green")
        plt.title(f"{title_prefix} Jerk")
        plt.ylabel("px/s³")
        plt.grid(True)

        # --- Jounce ---
        plt.subplot(4, 1, 4)
        plt.plot(frames, jounce, label="Jounce", color="red")
        plt.title(f"{title_prefix} Jounce")
        plt.ylabel("px/s⁴")
        plt.xlabel("Frame")
        plt.grid(True)

        plt.tight_layout()

        # Create ./plots directory if missing
        filename = f"src/visualizations/plots/{title_prefix}_stats.png"
        plt.savefig(filename, dpi=300)

        plt.show()
