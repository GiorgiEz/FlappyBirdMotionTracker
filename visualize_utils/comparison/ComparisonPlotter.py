import matplotlib.pyplot as plt
import numpy as np
import os
from visualize_utils.comparison.ComparisonStore import ComparisonStore


class ComparisonPlotter:
    """
    Generates comparison figures for:
        speed, acceleration, jerk, jounce
    using a 2×2 subplot layout.
    """

    def __init__(self, save_root: str = "visualizations"):
        self.store = ComparisonStore()
        self.save_root = save_root

    def _add_value_labels(self, ax, bars):
        """Write numeric values above bars."""
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    def plot_comparison(self, object_name, save_folder="comparisons"):
        fs = self.store.get("from_scratch", object_name)
        bi = self.store.get("built_in", object_name)

        if fs is None or bi is None:
            print(f"[WARNING] Missing stats for {object_name}, skipping plot.")
            return

        stats = ["speed", "acceleration", "jerk", "jounce"]
        labels = ["Speed", "Acceleration", "Jerk", "Jounce"]

        fs_means = [float(np.mean(fs[s])) for s in stats]
        bi_means = [float(np.mean(bi[s])) for s in stats]

        out_dir = f"{self.save_root}/{save_folder}"
        os.makedirs(out_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        fig.suptitle(f"{object_name.upper()} — From Scratch vs. Built-In", fontsize=18)

        for ax, label, fs_val, bi_val in zip(axes, labels, fs_means, bi_means):
            bars = ax.bar(
                ["From Scratch", "Built-In"],
                [fs_val, bi_val],
                color=["steelblue", "orange"],
            )

            # Add numeric labels above bars
            self._add_value_labels(ax, bars)

            ax.set_title(label, fontsize=14)
            ax.set_ylabel("Average Value")
            ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        save_path = f"{out_dir}/{object_name}_comparison.png"
        plt.savefig(save_path, dpi=250)
        plt.close()

        print(f"Saved comparison plot: {save_path}")

    def plot_all_comparisons(self):
        for obj in ["bird", "top_pipe", "bottom_pipe"]:
            self.plot_comparison(obj)
