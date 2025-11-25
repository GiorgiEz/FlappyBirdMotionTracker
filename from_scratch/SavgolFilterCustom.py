import numpy as np

class SavgolFilterCustom:
    """
    Fully from-scratch implementation of the Savitzky–Golay filter.
    Supports:
        - arbitrary odd window length
        - arbitrary polynomial order (<= window_length - 1)
        - symmetric padding
        - 1D smoothing for any numeric signal

    Usage:
        sg = SavgolFilterCustom(window_length=21, polyorder=3)
        y_smooth = sg.apply(y)
    """

    def __init__(self, window_length=21, polyorder=3):
        if window_length % 2 == 0:
            raise ValueError("window_length must be odd.")
        if polyorder >= window_length:
            raise ValueError("polyorder must be < window_length")
        if polyorder < 0:
            raise ValueError("polyorder must be >= 0")

        self.window_length = window_length
        self.polyorder = polyorder
        self.coeffs = self._compute_coeffs(window_length, polyorder)

    # Compute Savitzky–Golay convolution coefficients
    @staticmethod
    def _compute_coeffs(window_length, polyorder):
        """
        Computes SG convolution coefficients using pseudoinverse.
        Returns vector of shape (window_length,).
        """
        half = window_length // 2

        # row index i corresponds to x = -half ... +half
        # column index j corresponds to x^j (power j)
        X = np.arange(-half, half + 1, dtype=np.float64)[:, None] ** np.arange(polyorder + 1)

        # Pseudoinverse of design matrix
        X_pinv = np.linalg.pinv(X)

        # Row 0 gives smoothed signal at center of window
        return X_pinv[0]

    # Apply SG filter to 1D array
    def apply(self, y):
        """
        Apply Savitzky–Golay smoothing to 1D data.
        y : array-like shape (N,)

        Returns smoothed array of same shape.
        """

        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        w = self.window_length

        if n < w:
            return y.copy()  # not enough samples

        half = w // 2
        coeffs = self.coeffs

        # Symmetric padding (same as SciPy mode="mirror")
        y_pad = np.pad(y, (half, half), mode='reflect')

        # Convolution: reverse coeffs for correct orientation
        y_smooth = np.convolve(y_pad, coeffs[::-1], mode='valid')

        return y_smooth.astype(np.float32)
