# from_scratch/main_from_scratch.py

import pathlib
from from_scratch.Video import Video
from from_scratch.PreprocessVideo import PreprocessVideo
from from_scratch.MotionDetection import MotionDetection
from from_scratch.ConnectedComponents import ConnectedComponents
from from_scratch.ComponentGrouper import ComponentGrouper
from visualize_utils.FrameVisualizer import FrameVisualizer
from from_scratch.TrajectoryAnalyzer import TrajectoryAnalyzer
from visualize_utils.Plotter import Plotter
from visualize_utils.comparison.ComparisonStore import ComparisonStore


def main_from_scratch(visualizations_root, video_path):
    """ Pipeline to run the From-Scratch implementation of motion tracking algorithm """

    PROJECT_ROOT = pathlib.Path(__file__).parent.parent
    VIDEO_PATH = PROJECT_ROOT / "videos" / video_path
    sample_frame_index = 11

    """ 1. Load video + convert to grayscale """
    print("FROM SCRATCH IMPLEMENTATION: ")
    video = Video(str(VIDEO_PATH), frames=[])
    fps = video.get_fps()

    video.convert_to_grayscale()
    video.frames = video.frames[5:]  # First 5 frames doesn't really give much value, so we remove them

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

    analyzer = TrajectoryAnalyzer(fps)
    bird_stats = analyzer.compute_vel_acc_jerk_jounce(bird_path)
    top_pipe_stats = analyzer.compute_vel_acc_jerk_jounce(pipe_top_path)
    bottom_pipe_stats = analyzer.compute_vel_acc_jerk_jounce(pipe_bottom_path)

    store = ComparisonStore()
    store.store("from_scratch", "bird", bird_stats)
    store.store("from_scratch", "top_pipe", top_pipe_stats)
    store.store("from_scratch", "bottom_pipe", bottom_pipe_stats)

    """ . Visualize """
    viz = FrameVisualizer(save_root=visualizations_root)
    viz.visualize_frame_pipeline(
        index=sample_frame_index,
        video_frames=video.frames,
        processed_frames=processor.frames,
        masks=motion.masks,
        components_per_frame=cc.components_per_frame,
        trajectory_point_triplet=(
            bird_path[sample_frame_index],
            pipe_top_path[sample_frame_index],
            pipe_bottom_path[sample_frame_index]
        ),
        subfolder="from_scratch"
    )

    plotter = Plotter(save_root=visualizations_root)
    plotter.plot_stats(bird_stats, "Bird (From Scratch)", subfolder="from_scratch")
    plotter.plot_stats(top_pipe_stats, "Top Pipe (From Scratch)", subfolder="from_scratch")
    plotter.plot_stats(bottom_pipe_stats, "Bottom Pipe (From Scratch)", subfolder="from_scratch")
