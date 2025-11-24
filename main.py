# main.py
from from_scratch.main_from_scratch import main_from_scratch
from built_in.main_built_in import main_built_in
from visualize_utils.comparison.ComparisonPlotter import ComparisonPlotter


if __name__ == "__main__":
    main_from_scratch()
    main_built_in()

    plotter = ComparisonPlotter()
    plotter.plot_all()
