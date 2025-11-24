import cv2
import numpy as np


class ComponentExtractor:
    """
    Connected components using OpenCV's connectedComponentsWithStats.
    """

    def __init__(self, masks: list[np.ndarray], min_area: int = 30):
        self.masks = masks
        self.min_area = min_area
        self.components_per_frame: list[dict[int, dict]] = []

    def compute(self) -> None:
        for idx, mask in enumerate(self.masks):
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )

            comps: dict[int, dict] = {}
            # Label 0 = background
            for lb in range(1, num_labels):
                x, y, w, h, area = stats[lb]
                if area < self.min_area:
                    continue

                cx, cy = centroids[lb]
                comps[lb] = {
                    "area": int(area),
                    "centroid": (float(cx), float(cy)),
                    "bbox": (int(x), int(y), int(x + w - 1), int(y + h - 1)),
                }

            self.components_per_frame.append(comps)

        print(f"[ComponentExtractor] Processed {len(self.components_per_frame)} frames.")
