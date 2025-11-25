# Flappy Bird Motion Tracking

### From-Scratch vs. Built-In Implementations

This project analyzes object motion (bird + pipes) in Flappy Bird gameplay footage using:

1. A **from-scratch** computer vision pipeline
2. A **built-in / library-based** implementation
3. A comparison of both
4. A demonstration of **failure** under complex backgrounds (clouds, particles)

The goal is to estimate **speed**, **acceleration**, **jerk**, and **jounce** for each object and evaluate how robust the system is under different video conditions.

---

# Table of Contents

* [1. Project Overview](#1-project-overview)
* [2. Directory Structure](#2-directory-structure)
* [3. From-Scratch Pipeline](#3-from-scratch-pipeline)
* [4. Built-In Pipeline](#4-built-in-pipeline)
* [5. Comparisons](#5-comparisons)
* [6. Failure Case](#6-failure-case)
* [7. How to Run](#7-how-to-run)
* [8. Results Overview](#8-results-overview)
* [9. Notes](#9-notes)

---

# 1. Project Overview

We process a gameplay video of Flappy Bird, identify three moving objects:

* Bird
* Top pipe
* Bottom pipe

Then compute:

* **Speed (px/s)**
* **Acceleration (px/s²)**
* **Jerk (px/s³)**
* **Jounce (px/s⁴)**

We implement this twice:

### A. **From-Scratch Implementation**

Everything is written manually:

* Custom grayscale conversion
* Custom background subtraction
* Hand-written connected components
* Custom KMeans
* Temporal filtering
* Manual Savitzky-Golay filter
* Finite-difference derivative computation

### B. **Built-In Implementation**

Uses optimized library functions:

* OpenCV grayscale
* OpenCV background subtractor
* OpenCV connected components
* sklearn KMeans
* scipy Savitzky-Golay
* numpy vectorized derivatives

The built-in version is significantly **faster** and **more stable**.

---

# 2. Directory Structure

```
visualizations/
    built_in/
        bird_stats.png
        top_pipe_stats.png
        bottom_pipe_stats.png
    comparisons/
        bird_comparison.png
        top_pipe_comparison.png
        bottom_pipe_comparison.png
    from_scratch/
        bird_stats.png
        top_pipe_stats.png
        bottom_pipe_stats.png

visualizations_failure/
    built_in/
    from_scratch/
    comparisons/
```

* `visualizations/` → output plots from **normal (working) videos**
* `visualizations_failure/` → output plots from **failure case video**
* Each contains:

  * from_scratch plots
  * built_in plots
  * side-by-side comparison plots

---

# 3. From-Scratch Pipeline

This pipeline recreates computer vision fundamentals manually, including:

### Components implemented manually

✔ Grayscale conversion
✔ Custom smoothing
✔ Custom frame differencing
✔ Custom binary thresholding
✔ Fully manual 2-pass connected components with Union-Find
✔ Custom KMeans
✔ Bird/pipe clustering logic
✔ Manual temporal filtering
✔ Savitzky-Golay implemented from scratch (polynomial least squares)
✔ Finite-difference derivatives for speed, acceleration, jerk, jounce

### Output example (from_scratch)

Place your images here:

```
![Bird Stats From Scratch](visualizations/from_scratch/bird_stats.png)
![Top Pipe Stats From Scratch](visualizations/from_scratch/top_pipe_stats.png)
![Bottom Pipe Stats From Scratch](visualizations/from_scratch/bottom_pipe_stats.png)
```

---

# 4. Built-In Pipeline

Uses optimized functions from:

* OpenCV (`cv2`)
* numpy
* scipy
* sklearn

### Components

✔ Faster grayscale & smoothing
✔ OpenCV’s background subtractor
✔ OpenCV CC with stats
✔ sklearn KMeans
✔ scipy Savitzky-Golay
✔ vectorized finite differences

This version is **much faster**, more robust, and more accurate.

### Output example (built_in)

```
![Bird Stats Built-In](visualizations/built_in/bird_stats.png)
![Top Pipe Stats Built-In](visualizations/built_in/top_pipe_stats.png)
![Bottom Pipe Stats Built-In](visualizations/built_in/bottom_pipe_stats.png)
```

---

# 5. Comparisons

To compare the two implementations, we generate four bar plots:

* Speed
* Acceleration
* Jerk
* Jounce

Each bar plot shows:

* **From Scratch**
* **Built-In**

For each object.

Example:

```
![Bird Comparison](visualizations/comparisons/bird_comparison.png)
![Top Pipe Comparison](visualizations/comparisons/top_pipe_comparison.png)
![Bottom Pipe Comparison](visualizations/comparisons/bottom_pipe_comparison.png)
```

---

# 6. Failure Case

To demonstrate where the pipeline breaks, we modified the game to include:

* Moving clouds (parallax layers)
* Rain particle system
* Camera shake
* Higher visual noise

This breaks:

* Motion detection
* Connected components
* KMeans grouping
* Object identification

We provide failure visualizations:

```
![Bird Failure](visualizations_failure/from_scratch/bird_stats.png)
![Comparison Failure](visualizations_failure/comparisons/bird_comparison.png)
```

This clearly shows the limitations of the from-scratch pipeline and even stresses the built-in version.

---

# 7. How to Run

### From Scratch

```
python main.py
```

### Built In

```
python built_in_main.py
```

Both produce:

* Per-frame statistics
* Averages
* Visualizations into respective folders

---

# 8. Results Overview

### Performance

* **Built-In** runs significantly faster
* **From Scratch** is slower but educational and transparent

### Accuracy

* Built-in is more stable
* From-scratch produces acceptable but noisier trajectories

### Failure Case

* Both pipelines break when background motion becomes complex
* This is expected: frame differencing cannot isolate moving objects in a moving background

---

# 9. Notes

* All comparisons are generated automatically using `ComparisonStore` and `ComparisonPlotter`
* Visualization directories are created dynamically
* You can replace the gameplay video to test other motion patterns

---

If you want, I can also generate:

✔ A PDF version
✔ A LaTeX version
✔ A GitHub-styled README with badges
✔ A flowchart diagram of the entire pipeline
