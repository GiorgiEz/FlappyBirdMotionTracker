# built_in/main_built_in.py

import pathlib
from built_in.VideoLoader import VideoLoader
from built_in.Preprocessor import Preprocessor
from built_in.MotionDetector import MotionDetector
from built_in.ComponentExtractor import ComponentExtractor
from built_in.ObjectGrouper import ObjectGrouper
from built_in.TrajectoryAnalyzerBuiltIn import TrajectoryAnalyzerBuiltIn
from visualize_utils.Plotter import Plotter
from visualize_utils.FrameVisualizer import FrameVisualizer
from visualize_utils.comparison.ComparisonStore import ComparisonStore


def main_built_in(visualizations_root, video_path):
    """ Pipeline to run the Built-in implementation of motion tracking algorithm """

    PROJECT_ROOT = pathlib.Path(__file__).parent
    VIDEO_PATH = PROJECT_ROOT.parent / "videos" / video_path
    sample_frame_index = 11

    """ 1. Load video """
    print("\nBUILT IN IMPLEMENTATION: ")
    loader = VideoLoader(str(VIDEO_PATH))
    loader.load_gray()
    fps = loader.fps

    """ 2. Preprocess frames """
    pre = Preprocessor(loader.frames)
    pre.auto_crop()
    pre.horizontal_smooth(ksize=5)

    """ 3. Motion detection using built-in background subtractor """
    motion = MotionDetector(pre.frames)
    motion.compute(thresh=50)

    """ 4. Connected components using cv2.connectedComponentsWithStats """
    extractor = ComponentExtractor(motion.masks, min_area=30)
    extractor.compute()

    """ 5. Group objects with sklearn KMeans """
    grouper = ObjectGrouper(k=3, bird_x_min=50, bird_x_max=90)
    trajectories = grouper.track_all_frames(extractor.components_per_frame)

    bird_path = trajectories["bird"][5:]
    top_pipe_path = trajectories["pipe_top"][5:]
    bottom_pipe_path = trajectories["pipe_bottom"][5:]

    print(f"Total tracked frames: {len(bird_path)}")
    print(f"Sample bird point at frame {sample_frame_index}:", bird_path[sample_frame_index])

    """ 6. Built-in trajectory analysis (Savitzky–Golay + finite differences) """
    analyzer = TrajectoryAnalyzerBuiltIn(fps)

    bird_stats = analyzer.compute(bird_path, smooth=True)
    top_pipe_stats = analyzer.compute(top_pipe_path, smooth=True)
    bottom_pipe_stats = analyzer.compute(bottom_pipe_path, smooth=True)

    store = ComparisonStore()
    store.store("built_in", "bird", bird_stats)
    store.store("built_in", "top_pipe", top_pipe_stats)
    store.store("built_in", "bottom_pipe", bottom_pipe_stats)

    """ 7. Visualize stats and Frames """
    plotter = Plotter(save_root=visualizations_root)
    plotter.plot_stats(bird_stats, "Bird (Built-In)", subfolder="built_in")
    plotter.plot_stats(top_pipe_stats, "Top Pipe (Built-In)", subfolder="built_in")
    plotter.plot_stats(bottom_pipe_stats, "Bottom Pipe (Built-In)", subfolder="built_in")

    viz = FrameVisualizer(save_root=visualizations_root)

    viz.visualize_frame_pipeline(
        index=sample_frame_index,
        video_frames=loader.frames,
        processed_frames=pre.frames,
        masks=motion.masks,
        components_per_frame=extractor.components_per_frame,
        trajectory_point_triplet=(
            bird_path[sample_frame_index],
            top_pipe_path[sample_frame_index],
            bottom_pipe_path[sample_frame_index]
        ),
        subfolder="built_in"
    )
