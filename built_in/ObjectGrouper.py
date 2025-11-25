import numpy as np
from sklearn.cluster import KMeans


class ObjectGrouper:
    """
    Use scikit-learn KMeans to group components per frame into
    3 vertical bands: top pipe, mid (bird), bottom pipe.
    """

    def __init__(self, k: int = 3, bird_x_min: float = 50.0, bird_x_max: float = 90.0):
        self.k = k
        self.bird_x_min = bird_x_min
        self.bird_x_max = bird_x_max

    def _identify_frame_objects(self, comps: dict[int, dict]) -> dict:
        if len(comps) < self.k:
            return {"bird": None, "pipe_top": None, "pipe_bottom": None}

        labels = list(comps.keys())
        centroids = np.array([comps[lb]["centroid"] for lb in labels], dtype=np.float32)

        # Run KMeans on (x,y)
        kmeans = KMeans(n_clusters=self.k, n_init=5, random_state=0)
        kmeans.fit(centroids)

        centers = kmeans.cluster_centers_
        cluster_ids = kmeans.labels_

        # Sort clusters by y → top, mid, bottom
        order = np.argsort(centers[:, 1])
        top_id, mid_id, bot_id = order

        # Map cluster → list of component indices
        cluster_to_indices = {c: [] for c in range(self.k)}
        for i, c in enumerate(cluster_ids):
            cluster_to_indices[c].append(i)

        # Helper to get a representative centroid for a cluster
        def cluster_center(idx):
            return tuple(centers[idx])

        # Identify bird: we expect bird x to be in [bird_x_min, bird_x_max]
        bird_index = None
        candidates = cluster_to_indices[mid_id]

        # 1) Prefer centroid inside x range
        best_dx = float("inf")
        for i in candidates:
            x, y = centroids[i]
            if self.bird_x_min <= x <= self.bird_x_max:
                dx = abs(x - (self.bird_x_min + self.bird_x_max) / 2.0)
                if dx < best_dx:
                    best_dx = dx
                    bird_index = i

        # 2) If none inside range, pick smallest x in mid cluster
        if bird_index is None and candidates:
            best_x = float("inf")
            for i in candidates:
                x, y = centroids[i]
                if x < best_x:
                    best_x = x
                    bird_index = i

        # 3) As absolute fallback, smallest x across all components
        if bird_index is None:
            best_x = float("inf")
            for i in range(len(centroids)):
                x, y = centroids[i]
                if x < best_x:
                    best_x = x
                    bird_index = i

        bird_centroid = tuple(centroids[bird_index]) if bird_index is not None else None

        return {
            "bird": bird_centroid,
            "pipe_top": cluster_center(top_id),
            "pipe_bottom": cluster_center(bot_id),
        }

    def track_all_frames(self, components_per_frame_list: list[dict[int, dict]]) -> dict:
        bird_path: list[tuple[float, float] | None] = []
        pipe_top_path: list[tuple[float, float] | None] = []
        pipe_bottom_path: list[tuple[float, float] | None] = []

        for t, comps in enumerate(components_per_frame_list):
            obj = self._identify_frame_objects(comps)
            bird_path.append(obj["bird"])
            pipe_top_path.append(obj["pipe_top"])
            pipe_bottom_path.append(obj["pipe_bottom"])

        print("[ObjectGrouper] Tracked objects across all frames.")
        return {
            "bird": bird_path,
            "pipe_top": pipe_top_path,
            "pipe_bottom": pipe_bottom_path,
        }
