# main.py
import pathlib
from src.Video import Video
from src.PreprocessVideo import PreprocessVideo
from src.MotionDetection import MotionDetection
from src.ConnectedComponents import ConnectedComponents
from src.ComponentGrouper import ComponentGrouper
from src.Visualize import Visualize



if __name__ == "__main__":
    PROJECT_ROOT = pathlib.Path(__file__).parent
    VIDEO_PATH = PROJECT_ROOT / "videos" / "FlappyBirdVid480p.mp4"
    sample_frame_index = 2

    """ 1. Load video + convert to grayscale """
    video = Video(str(VIDEO_PATH), frames=[])
    fps = video.get_fps()

    video.convert_to_grayscale()

    print(f"Loaded {len(video.frames)} frames at {fps:.2f} FPS")
    print("Original frame shape:", video.frames[sample_frame_index].shape)

    """ 2. Preprocessing (crop + blur) """
    processor = PreprocessVideo(video.frames)

    processor.auto_crop_frame()  # Auto-crop black bars
    processor.smooth_frames_horizontal(kernel_size=5)  # Smooth cropped frames horizontally

    print("Final frame shape after smoothing:", processor.frames[sample_frame_index].shape)

    """ 3. Motion detection on preprocessed frames """
    motion = MotionDetection(processor.frames)
    motion.generate_motion_masks(threshold=0.04)

    """ 4. Computing connected components, grouping and clustering objects """
    cc = ConnectedComponents(motion.masks)
    cc.compute()

    print(f"Labels for frame {sample_frame_index}:", cc.labels_per_frame[sample_frame_index])
    print(f"Components in frame {sample_frame_index}:", cc.components_per_frame[sample_frame_index])

    grouper = ComponentGrouper(k=3)
    identified_objects = grouper.identify_objects(cc.components_per_frame[sample_frame_index])

    print(f"\n=== IDENTIFIED OBJECTS (FRAME {sample_frame_index}) ===")
    print("Bird label: ", identified_objects["bird_label"])
    print("Bird centroid: ", identified_objects['bird_centroid'])
    print("Pipe TOP centroid: ", identified_objects["pipe_top_centroid"])
    print("Pipe BOTTOM centroid: ", identified_objects["pipe_bottom_centroid"])
    print("Cluster assignments: ", identified_objects["cluster_assignments"])

    """ . Visualize """
    visualize = Visualize(identified_objects, sample_frame_index, video, processor, motion, cc)
    visualize.main()
