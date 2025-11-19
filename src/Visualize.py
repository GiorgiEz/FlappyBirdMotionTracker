import matplotlib.pyplot as plt


class Visualize:
    def __init__(self, identified_objects, sample_frame_index, video, processor, motion, cc):
        self.identified_objects = identified_objects
        self.sample_frame_index = sample_frame_index
        self.video = video
        self.processor = processor
        self.motion = motion
        self.cc = cc

    def visualize_objects(self, frame):
        """
        Draws bird centroid + two pipe centroids with different colors and markers.
        Input 'objects' comes directly from result = grouper.identify_objects(...)
        """
        plt.figure(figsize=(6, 8))
        plt.imshow(frame, cmap="gray", vmin=0, vmax=1)

        # Extract data
        bx, by = self.identified_objects["bird_centroid"]
        tx, ty = self.identified_objects["pipe_top_centroid"]
        bx2, by2 = self.identified_objects["pipe_bottom_centroid"]

        # --- BIRD (red star) ---
        plt.scatter([bx], [by], s=120, c="red", marker="*", label="Bird")
        plt.text(bx + 5, by, "Bird", color="red", fontsize=10)

        # --- TOP PIPE (yellow circle) ---
        plt.scatter([tx], [ty], s=120, c="yellow", marker="o", label="Top Pipe")
        plt.text(tx + 5, ty, "Top Pipe", color="yellow", fontsize=10)

        # --- BOTTOM PIPE (cyan circle) ---
        plt.scatter([bx2], [by2], s=120, c="cyan", marker="o", label="Bottom Pipe")
        plt.text(bx2 + 5, by2, "Bottom Pipe", color="cyan", fontsize=10)

        plt.title("Detected Objects – Frame")
        plt.axis("off")
        plt.show()

    def visualize_all_centroids(self, frame, components):
        plt.figure(figsize=(6, 10))
        plt.imshow(frame, cmap="gray", vmin=0, vmax=1)

        for lb, comp in components.items():
            cx, cy = comp["centroid"]
            plt.scatter([cx], [cy], s=50, c="lime")
            plt.text(cx + 3, cy, f"{lb}", fontsize=8, color="lime")

        plt.title("All Component Centroids (Before Clustering)")
        plt.axis("off")
        plt.show()

    def show_frame(self, frame, title=""):
        plt.figure(figsize=(6, 4))
        plt.imshow(frame, cmap="gray", vmin=0, vmax=1)
        plt.title(title)
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.show()

    def main(self):
        self.show_frame(self.video.frames[self.sample_frame_index], f"Original Grayscale Frame {self.sample_frame_index}")
        self.show_frame(self.processor.frames[self.sample_frame_index], f"Cropped + Smoothed Frame {self.sample_frame_index}")

        self.show_frame(self.motion.diffs[self.sample_frame_index], f"Difference Frame (0→1)")
        self.show_frame(self.motion.masks[self.sample_frame_index], f"Binary Motion Mask (0→1)")

        self.visualize_all_centroids(
            frame=self.cc.masks[self.sample_frame_index],
            components=self.cc.components_per_frame[self.sample_frame_index]
        )

        self.visualize_objects(frame=self.processor.frames[self.sample_frame_index])
