# from_scratch/ConnectedComponents.py

import numpy as np

class ConnectedComponents:
    def __init__(self, masks):
        self.masks = masks
        self.labels_per_frame = []
        self.components_per_frame = []

    def compute(self):
        for mask in self.masks:
            labels, components = self.connected_components(mask)
            self.labels_per_frame.append(labels)
            self.components_per_frame.append(components)

    def connected_components(self, mask):
        H, W = mask.shape
        labels = np.zeros((H, W), dtype=np.int32)

        # Union-Find data
        parent = {}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        current_label = 1

        # ---- FIRST PASS ----
        for y in range(H):
            row_labels = labels[y]
            row_mask = mask[y]
            row_labels_above = labels[y - 1] if y > 0 else None

            for x in range(W):
                if row_mask[x] == 0:
                    continue

                left = row_labels[x - 1] if x > 0 else 0
                up = row_labels_above[x] if row_labels_above is not None else 0

                if left == 0 and up == 0:
                    # New component
                    row_labels[x] = current_label
                    parent[current_label] = current_label
                    current_label += 1

                elif left != 0 and up == 0:
                    row_labels[x] = left

                elif left == 0 and up != 0:
                    row_labels[x] = up

                else:
                    # Both neighbors exist
                    if left == up:
                        row_labels[x] = left
                    else:
                        # Merge components
                        small = min(left, up)
                        large = max(left, up)
                        row_labels[x] = small
                        union(small, large)

        # ---- SECOND PASS: resolve final labels + accumulate component stats ----
        # stats[label] = [area, sum_x, sum_y, min_x, max_x, min_y, max_y]
        stats = {}

        for y in range(H):
            for x in range(W):
                lb = labels[y, x]
                if lb == 0:
                    continue

                root = find(lb)
                labels[y, x] = root

                if root not in stats:
                    stats[root] = [0, 0.0, 0.0, x, x, y, y]

                s = stats[root]
                s[0] += 1  # area
                s[1] += x  # sum_x
                s[2] += y  # sum_y
                s[3] = min(s[3], x)
                s[4] = max(s[4], x)
                s[5] = min(s[5], y)
                s[6] = max(s[6], y)

        # Build final components dict
        components = {}
        for lb, s in stats.items():
            area, sum_x, sum_y, min_x, max_x, min_y, max_y = s

            if area < 30:  # Removes very small components
                continue

            components[lb] = {
                "area": area,
                "centroid": (sum_x / area, sum_y / area),
                "bbox": (min_x, min_y, max_x, max_y),
            }

        return labels, components
