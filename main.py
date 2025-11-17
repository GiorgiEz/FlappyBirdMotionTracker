# main.py
import pathlib
import matplotlib.pyplot as plt
import numpy as np
from src.Video import Video
from src.PreprocessVideo import PreprocessVideo
from src.MotionDetection import MotionDetection



def show_frame(frame, title=""):
    plt.figure(figsize=(6, 4))
    plt.imshow(frame, cmap="gray", vmin=0, vmax=1)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.show()



if __name__ == "__main__":
    PROJECT_ROOT = pathlib.Path(__file__).parent
    VIDEO_PATH = PROJECT_ROOT / "videos" / "FlappyBirdVid480p.mp4"

    """ 1. Load video + convert to grayscale """
    video = Video(str(VIDEO_PATH), frames=[])
    fps = video.get_fps()

    video.convert_to_grayscale()

    print(f"Loaded {len(video.frames)} frames at {fps:.2f} FPS")
    print("Original frame shape:", video.frames[0].shape)

    """ 2. Preprocessing (crop + blur) """
    processor = PreprocessVideo(video.frames)

    processor.auto_crop_frame()  # Auto-crop black bars
    processor.smooth_frames_horizontal(kernel_size=5)  # Smooth cropped frames horizontally

    print("Final frame shape after smoothing:", processor.frames[0].shape)

    """ 3. Motion detection on preprocessed frames """
    motion = MotionDetection(processor.frames)
    motion.generate_motion_masks(threshold=0.04)

    """ . Visualize """
    show_frame(video.frames[0], "Original Grayscale Frame 0")
    show_frame(processor.frames[0], "Cropped + Smoothed Frame 0")

    show_frame(motion.diffs[0], "Difference Frame (0→1)")
    show_frame(motion.masks[0], "Binary Motion Mask (0→1)")
