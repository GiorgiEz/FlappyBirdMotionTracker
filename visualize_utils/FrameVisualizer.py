# visualize_utils/FrameVisualizer.py

import os
import matplotlib.pyplot as plt


class FrameVisualizer:
    """
    Unified visualization tool for both 'from scratch' and 'built-in' implementations.
    Used to visualize:
        - original grayscale frames
        - cropped/smoothed frames
        - binary motion masks
        - all connected-component centroids
        - detected bird + pipe centroids
    """

    def __init__(self, save_root="visualizations"):
        self.save_root = save_root

    def ensure_dir(self, subfolder: str):
        path = os.path.join(self.save_root, subfolder)
        os.makedirs(path, exist_ok=True)
        return path

    # BASIC FRAME PLOTTING
    def plot_frame(self, frame, title, subfolder, filename=None):
        save_dir = self.ensure_dir(subfolder)

        plt.figure(figsize=(6, 8))
        plt.imshow(frame, cmap="gray", vmin=0, vmax=1)
        plt.title(title)
        plt.axis("off")
        plt.tight_layout(pad=0)

        if filename:
            path = os.path.join(save_dir, filename)
            plt.savefig(path, dpi=150)
            print(f"[FrameVisualizer] Saved: {path}")

        plt.show()

    # ALL COMPONENT CENTROIDS
    def plot_all_centroids(self, frame, components, title, subfolder, filename=None):
        save_dir = self.ensure_dir(subfolder)

        plt.figure(figsize=(6, 8))
        plt.imshow(frame, cmap="gray", vmin=0, vmax=1)

        for lb, comp in components.items():
            cx, cy = comp["centroid"]
            plt.scatter([cx], [cy], s=50, c="lime")
            plt.text(cx + 3, cy, str(lb), fontsize=7, color="lime")

        plt.title(title)
        plt.axis("off")

        if filename:
            path = os.path.join(save_dir, filename)
            plt.savefig(path, dpi=150)
            print(f"[FrameVisualizer] Saved: {path}")

        plt.show()

    # FINAL DETECTED OBJECTS (bird + top pipe + bottom pipe)
    def plot_detected_objects(self, frame, bird, top_pipe, bottom_pipe, title, subfolder, filename=None):
        save_dir = self.ensure_dir(subfolder)

        bx, by = bird
        tx, ty = top_pipe
        bx2, by2 = bottom_pipe

        plt.figure(figsize=(6, 8))
        plt.imshow(frame, cmap="gray", vmin=0, vmax=1)

        # Bird
        plt.scatter([bx], [by], s=130, c="red", marker="*", label="Bird")
        plt.text(bx + 4, by, "Bird", color="red")

        # Top pipe
        plt.scatter([tx], [ty], s=100, c="yellow", marker="o", label="Top Pipe")
        plt.text(tx + 4, ty, "Top Pipe", color="yellow")

        # Bottom pipe
        plt.scatter([bx2], [by2], s=100, c="cyan", marker="o", label="Bottom Pipe")
        plt.text(bx2 + 4, by2, "Bottom Pipe", color="cyan")

        plt.title(title)
        plt.axis("off")

        if filename:
            path = os.path.join(save_dir, filename)
            plt.savefig(path, dpi=150)
            print(f"[FrameVisualizer] Saved: {path}")

        plt.show()

    # MASTER VISUALIZATION PIPELINE FOR ONE FRAME
    def visualize_frame_pipeline(
        self,
        index,
        video_frames,
        processed_frames,
        masks,
        components_per_frame,
        trajectory_point_triplet,
        subfolder="from_scratch"
    ):
        """
        trajectory_point_triplet = (bird_centroid, top_pipe_centroid, bottom_pipe_centroid)
        """

        bird, top, bottom = trajectory_point_triplet

        # 1. original grayscale
        self.plot_frame(
            frame=video_frames[index],
            title=f"Original Frame {index}",
            subfolder=subfolder,
            filename=f"frame_{index}_original.png"
        )

        # 2. cropped + smoothed
        self.plot_frame(
            frame=processed_frames[index],
            title=f"Processed Frame {index}",
            subfolder=subfolder,
            filename=f"frame_{index}_processed.png"
        )

        # 3. motion mask
        self.plot_frame(
            frame=masks[index],
            title=f"Motion Mask {index}",
            subfolder=subfolder,
            filename=f"frame_{index}_mask.png"
        )

        # 4. all CC centroids
        self.plot_all_centroids(
            frame=masks[index],
            components=components_per_frame[index],
            title=f"All Connected Component Centroids – {index}",
            subfolder=subfolder,
            filename=f"frame_{index}_cc_centroids.png"
        )

        # 5. detected final objects
        self.plot_detected_objects(
            frame=processed_frames[index],
            bird=bird,
            top_pipe=top,
            bottom_pipe=bottom,
            title=f"Detected Objects – {index}",
            subfolder=subfolder,
            filename=f"frame_{index}_detected_objects.png"
        )
