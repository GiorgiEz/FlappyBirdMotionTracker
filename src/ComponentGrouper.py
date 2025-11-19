import numpy as np
from src.KMeans import KMeans


class ComponentGrouper:
    def __init__(self, k=3, bird_min_area=40, bird_max_area=200):
        self.k = k
        self.bird_min_area = bird_min_area
        self.bird_max_area = bird_max_area

    def extract_features(self, components):
        """
        Extract [x, y] centroid features for K-Means.
        """
        X = []
        labels = []

        for lb, comp in components.items():
            x, y = comp["centroid"]
            X.append([x, y])
            labels.append(lb)

        return np.array(X, dtype=np.float32), labels

    def cluster(self, components):
        """
        Run K-Means and group connected components.
        """
        X, comp_labels = self.extract_features(components)
        kmeans = KMeans(k=self.k)
        cluster_labels, cluster_centroids = kmeans.fit(X)

        cluster_map = {i: [] for i in range(self.k)}
        for comp_label, cl in zip(comp_labels, cluster_labels):
            cluster_map[cl].append(comp_label)

        return cluster_centroids, cluster_map

    def identify_objects(self, components_per_frame):
        """
        Identify bird and pipe objects using:
        - Vertical K-means clustering
        - Bounding box ratio selection for the bird
        """

        # --- Collect features from the first frame ---
        frame0 = components_per_frame
        centroids = []
        labels = []

        for lb, comp in frame0.items():
            y_centroid = comp["centroid"][1]
            centroids.append([0, y_centroid])  # vertical-only clustering
            labels.append(lb)

        centroids = np.array(centroids, dtype=np.float32)

        # --- K-means into 3 vertical groups ---
        cluster_centers, cluster_map = self.cluster(frame0)

        # Determine which cluster is top, mid, bottom based on y centroid
        sorted_indices = np.argsort(cluster_centers[:, 1])  # ascending by y
        top_cluster = sorted_indices[0]
        mid_cluster = sorted_indices[1]
        bottom_cluster = sorted_indices[2]

        # --- Identify the bird inside the middle cluster ---
        bird_label = None
        best_score = -1

        for lb in cluster_map[mid_cluster]:
            comp = frame0[lb]
            area = comp["area"]

            # Filter by area range first
            if not (self.bird_min_area <= area <= self.bird_max_area):
                continue

            # Compute bounding box aspect ratio
            x1, y1, x2, y2 = comp["bbox"]
            height = (y2 - y1) + 1
            width = (x2 - x1) + 1
            ratio = height / max(1, width)  # tall = large ratio

            # Higher ratio → more likely to be the bird
            if ratio > best_score:
                best_score = ratio
                bird_label = lb

        # Fallback: choose max-area in middle cluster
        if bird_label is None:
            best_area = -1
            for lb in cluster_map[mid_cluster]:
                comp = frame0[lb]
                area = comp["area"]
                if self.bird_min_area <= area <= self.bird_max_area:
                    if area > best_area:
                        best_area = area
                        bird_label = lb

        # If still none, pick the central component in Y
        if bird_label is None:
            closest = None
            best_dy = float("inf")
            pipe_midY = cluster_centers[mid_cluster][1]
            for lb in cluster_map[mid_cluster]:
                y = frame0[lb]["centroid"][1]
                dy = abs(y - pipe_midY)
                if dy < best_dy:
                    best_dy = dy
                    closest = lb
            bird_label = closest

        # --- Extract the centroids of the selected objects ---
        bird_centroid = frame0[bird_label]["centroid"]
        top_centroid = tuple(cluster_centers[top_cluster])
        bot_centroid = tuple(cluster_centers[bottom_cluster])

        # --- Return final result ---
        return {
            "bird_label": bird_label,
            "bird_centroid": bird_centroid,
            "pipe_top_centroid": top_centroid,
            "pipe_bottom_centroid": bot_centroid,
            "cluster_assignments": {
                "top_cluster": top_cluster,
                "mid_cluster": mid_cluster,
                "bottom_cluster": bottom_cluster
            }
        }

