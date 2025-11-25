# main.py
from from_scratch.main_from_scratch import main_from_scratch
from built_in.main_built_in import main_built_in
from visualize_utils.comparison.ComparisonPlotter import ComparisonPlotter


if __name__ == "__main__":
    """ Main pipeline to run both built-in and from-scratch implementations """

    visualizations_root = "visualizations"
    video_path = "FlappyBirdVid480p.mp4"

    main_from_scratch(visualizations_root, video_path)
    main_built_in(visualizations_root, video_path)

    plotter = ComparisonPlotter(save_root=visualizations_root)
    plotter.plot_all_comparisons()
