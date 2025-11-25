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
* [2. Visualizations Structure](#2-visualizations-structure)
* [3. From-Scratch Pipeline](#3-from-scratch-pipeline)
* [4. Built-In Pipeline](#4-built-in-pipeline)
* [5. Comparisons](#5-comparisons)
* [6. Failure Case](#6-failure-case)
* [7. How to Run](#7-how-to-run)
* [8. Results Overview](#8-results-overview)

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

# 2. Visualizations Structure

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
        ...
    comparisons/
        ...
    from_scratch/
        ...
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

![Bird Stats From Scratch](visualizations/from_scratch/Bird_(From_Scratch)_stats.png)
![Top Pipe Stats From Scratch](visualizations/from_scratch/Top_Pipe_(From_Scratch)_stats.png)
![Bottom Pipe Stats From Scratch](visualizations/from_scratch/Bottom_Pipe_(From_Scratch)_stats.png)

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

![Bird Stats Built-In](visualizations/built_in/Bird_(Built-In)_stats.png)
![Top Pipe Stats Built-In](visualizations/built_in/Top_Pipe_(Built-In)_stats.png)
![Bottom Pipe Stats Built-In](visualizations/built_in/Bottom_Pipe_(Built-In)_stats.png)

---

# 5. Comparisons

Motion Mask Comparison (Frame 11)
<table>
<tr>
<td align="center"><b>From Scratch</b></td>
<td align="center"><b>Built-In</b></td>
</tr>
<tr>
<td><img src="visualizations/from_scratch/frame_11_mask.png" width="95%"></td>
<td><img src="visualizations/built_in/frame_11_mask.png" width="95%"></td>
</tr>
</table>

Centroids Comparison (Frame 11)
<table>
<tr>
<td align="center"><b>From Scratch</b></td>
<td align="center"><b>Built-In</b></td>
</tr>
<tr>
<td><img src="visualizations/from_scratch/frame_11_cc_centroids.png" width="95%"></td>
<td><img src="visualizations/built_in/frame_11_cc_centroids.png" width="95%"></td>
</tr>
</table>

Clustered Objects Comparison (Frame 11)
<table>
<tr>
<td align="center"><b>From Scratch</b></td>
<td align="center"><b>Built-In</b></td>
</tr>
<tr>
<td><img src="visualizations/from_scratch/frame_11_detected_objects.png" width="95%"></td>
<td><img src="visualizations/built_in/frame_11_detected_objects.png" width="95%"></td>
</tr>
</table>

From Scratch implementation produces cleaner component maps and fewer false positives.
Built in implementation detects more components due to higher sensitivity.
Both implementations succeed detecting the motion and objects in the video.

To compare the two implementations, we generate four bar plots:

* Speed
* Acceleration
* Jerk
* Jounce

Each bar plot shows:

* **From Scratch**
* **Built-In**

For each object.

![Bird Comparison](visualizations/comparisons/bird_comparison.png)
![Top Pipe Comparison](visualizations/comparisons/top_pipe_comparison.png)
![Bottom Pipe Comparison](visualizations/comparisons/bottom_pipe_comparison.png)

---

# 6. Failure Case
To demonstrate where the pipeline breaks, I modified the game to include:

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

Clustered Objects Comparison (Frame 11)
<table>
<tr>
<td align="center"><b>From Scratch</b></td>
<td align="center"><b>Built-In</b></td>
</tr>
<tr>
<td><img src="visualizations_failure/from_scratch/frame_11_detected_objects.png" width="95%"></td>
<td><img src="visualizations_failure/built_in/frame_11_detected_objects.png" width="95%"></td>
</tr>
</table>

Here we can clearly see that both built-in and from-scratch implementations gets the objects wrong, even tho
built-in implementation holds better it still has tracking issues.

![Comparison Failure](visualizations_failure/comparisons/bird_comparison.png)

This clearly shows that even the average statistics are higher of the tracked objects, 
meaning this algorithm doesn't work as well for the video with higher visual noise.

---

# 7. How to Run

Inside main.py make sure visualization_root and video_path are initialized with correct values, then run it:

```
python main.py
```

Producing:

* Per-frame statistics
* Averages
* Visualizations into respective folders

---

# 8. Results Overview

### Performance

* **Built-In** runs significantly faster
* **From Scratch** is slower but educational and transparent

### Accuracy

* Built-in is more stable with speed and acceleration, but provides higher results with jerk and jounce
* From-scratch produces acceptable but noisier trajectories

### Failure Case

* Both pipelines break when background motion becomes complex
* This is expected: frame differencing cannot isolate moving objects in a moving background

---
