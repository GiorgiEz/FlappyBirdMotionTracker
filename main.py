# main.py
import pathlib
from src.Video import Video
from src.PreprocessVideo import PreprocessVideo
from src.MotionDetection import MotionDetection
from src.ConnectedComponents import ConnectedComponents
from src.ComponentGrouper import ComponentGrouper
from src.visualizations.Visualize import Visualize
from src.visualizations.VisualizeStatistics import VisualizeStatistics
from src.TrajectoryAnalyzer import TrajectoryAnalyzer
import numpy as np



if __name__ == "__main__":
    PROJECT_ROOT = pathlib.Path(__file__).parent
    VIDEO_PATH = PROJECT_ROOT / "videos" / "FlappyBirdVid480p.mp4"
    sample_frame_index = 11

    """ 1. Load video + convert to grayscale """
    video = Video(str(VIDEO_PATH), frames=[])
    fps = video.get_fps()

    video.convert_to_grayscale()
    video.frames = video.frames[5:]  # First 5 frames doesn't really give much value, so we remove it

    print(f"Loaded {len(video.frames)} frames at {fps:.2f} FPS")

    """ 2. Preprocessing (crop + blur) """
    processor = PreprocessVideo(video.frames)

    processor.auto_crop_frame()  # Auto-crop black bars
    processor.smooth_frames_horizontal(kernel_size=5)  # Smooth cropped frames horizontally

    print("Final frame shape after smoothing:", processor.frames[sample_frame_index].shape)

    """ 3. Motion detection on preprocessed frames """
    motion = MotionDetection(processor.frames)
    motion.generate_motion_masks(threshold=0.04)

    """ 4. Computing connected components """
    cc = ConnectedComponents(motion.masks)
    cc.compute()

    print(f"Labels for frame {sample_frame_index}:", cc.labels_per_frame[sample_frame_index])
    print(f"Components in frame {sample_frame_index}:", cc.components_per_frame[sample_frame_index])

    """ 5. Grouping components using KMeans clustering for every frame and saving centroids for future calculations """
    grouper = ComponentGrouper(k=3)
    trajectories = grouper.track_all_frames(cc.components_per_frame)

    bird_path = trajectories["bird"]
    pipe_top_path = trajectories["pipe_top"]
    pipe_bottom_path = trajectories["pipe_bottom"]

    print("Total frames:", len(bird_path))
    print("Sample bird point:", bird_path[sample_frame_index])
    print("Sample top pipe point:", pipe_top_path[sample_frame_index])
    print("Sample bottom pipe point:", pipe_bottom_path[sample_frame_index])

    for i in range(1, 480):
        print(f"Sample bird point at frame {i}:", pipe_top_path[i])

    analyzer = TrajectoryAnalyzer(fps)
    bird_stats = analyzer.compute_vel_acc_jerk_jounce(bird_path)
    top_pipe_stats = analyzer.compute_vel_acc_jerk_jounce(pipe_top_path)
    bottom_pipe_stats = analyzer.compute_vel_acc_jerk_jounce(pipe_bottom_path)

    print("\nBird Statistics:")
    print("Bird average speed (px/s):", np.mean(bird_stats["speed"]))
    print("Bird average acceleration (px/s^2):", np.mean(bird_stats["acceleration"]))
    print("Bird average jerk (px/s^3):", np.mean(bird_stats["jerk"]))
    print("Bird average jounce (px/s^4):", np.mean(bird_stats["jounce"]))

    print("\nTop Pipe Statistics:")
    print("Top Pipe average speed (px/s):", np.mean(top_pipe_stats["speed"]))
    print("Top Pipe average acceleration (px/s^2):", np.mean(top_pipe_stats["acceleration"]))
    print("Top Pipe average jerk (px/s^3):", np.mean(top_pipe_stats["jerk"]))
    print("Top Pipe average jounce (px/s^4):", np.mean(top_pipe_stats["jounce"]))

    print("\nBottom Pipe Statistics:")
    print("Bottom Pipe average speed (px/s):", np.mean(bottom_pipe_stats["speed"]))
    print("Bottom Pipe average acceleration (px/s^2):", np.mean(bottom_pipe_stats["acceleration"]))
    print("Bottom Pipe average jerk (px/s^3):", np.mean(bottom_pipe_stats["jerk"]))
    print("Bottom Pipe average jounce (px/s^4):", np.mean(bottom_pipe_stats["jounce"]))

    """ . Visualize """
    visualize = Visualize(trajectories, sample_frame_index, video, processor, motion, cc)
    visualize.main()

    VisualizeStatistics(bird_stats).plot_trajectory_stats()
