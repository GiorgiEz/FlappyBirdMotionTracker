import numpy as np


class KMeansCustom:
    def __init__(self, k=3, max_iter=100, tol=1e-4, random_state=0):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.centroids = None
        self.labels = None

    def _initialize_centroids(self, X):
        """
        Deterministic initialization:
        Pick k points evenly spaced in the dataset.
        Works well for small datasets (10–50 points).
        """
        n = X.shape[0]
        indices = np.linspace(0, n - 1, self.k).astype(int)
        return X[indices].copy()

    def fit(self, X):
        """
        X: numpy array shape (n_samples, n_features)
        """
        if X.shape[0] < self.k:
            raise ValueError("Not enough components to cluster")

        # Initialize
        self.centroids = self._initialize_centroids(X)

        for _ in range(self.max_iter):
            # Step 1: assignment
            distances = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
            labels = np.argmin(distances, axis=1)

            # Step 2: recompute centroids
            new_centroids = np.zeros_like(self.centroids)
            for c in range(self.k):
                points = X[labels == c]
                if len(points) > 0:
                    new_centroids[c] = points.mean(axis=0)
                else:
                    # handle empty cluster: reinitialize
                    new_centroids[c] = self.centroids[c]

            # check convergence
            shift = np.linalg.norm(self.centroids - new_centroids)
            self.centroids = new_centroids

            if shift < self.tol:
                break

        self.labels = labels
        return labels, self.centroids

    def predict(self, X):
        """
        Assign labels based on trained centroids.
        """
        distances = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(distances, axis=1)
