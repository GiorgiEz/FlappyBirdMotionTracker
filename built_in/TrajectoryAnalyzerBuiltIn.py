import numpy as np
from scipy.signal import savgol_filter
from scipy.signal import medfilt


class TrajectoryAnalyzerBuiltIn:
    """
    Built-in trajectory analysis: Savitzky–Golay smoothing + finite differences.
    Returns per-frame arrays for speed, acceleration, jerk, jounce.
    """

    def __init__(self, fps: float):
        self.fps = fps

    @staticmethod
    def _forward_fill(points):
        filled = []
        last = None
        for p in points:
            if p is None:
                if last is None:
                    filled.append(np.array([0.0, 0.0], dtype=np.float32))
                else:
                    filled.append(last.copy())
            else:
                arr = np.array(p, dtype=np.float32)
                filled.append(arr)
                last = arr
        return np.stack(filled, axis=0)

    @staticmethod
    def _smooth_1d(y: np.ndarray) -> np.ndarray:
        n = len(y)
        if n < 5:
            return y
        # choose odd window length <= n
        win = min(21, n)
        if win % 2 == 0:
            win -= 1
        if win < 5:
            return y
        return savgol_filter(y, window_length=win, polyorder=3)

    def _finite_diff(self, arr: np.ndarray) -> np.ndarray:
        diff = arr[1:] - arr[:-1]
        diff = np.vstack((np.zeros_like(diff[0:1]), diff))
        return diff * self.fps

    def compute(self, trajectory, smooth: bool = True) -> dict:
        """
        trajectory: list of (x, y) or None
        Returns dict with arrays:
          - position (Nx2)
          - speed, acceleration, jerk, jounce (N,)
        """
        if trajectory is None or len(trajectory) == 0:
            return {
                "position": np.zeros((0, 2), dtype=np.float32),
                "speed": np.array([]),
                "acceleration": np.array([]),
                "jerk": np.array([]),
                "jounce": np.array([]),
            }

        traj = self._forward_fill(trajectory)

        if smooth:
            x = medfilt(traj[:, 0], kernel_size=5)
            y = medfilt(traj[:, 1], kernel_size=5)
            x_s = self._smooth_1d(x)
            y_s = self._smooth_1d(y)
            traj = np.column_stack((x_s, y_s)).astype(np.float32)

        vel = self._finite_diff(traj)
        acc = self._finite_diff(vel)
        jerk = self._finite_diff(acc)
        jounce = self._finite_diff(jerk)

        speed = np.linalg.norm(vel, axis=1)
        accel_mag = np.linalg.norm(acc, axis=1)
        jerk_mag = np.linalg.norm(jerk, axis=1)
        jounce_mag = np.linalg.norm(jounce, axis=1)

        return {
            "position": traj,
            "speed": speed,
            "acceleration": accel_mag,
            "jerk": jerk_mag,
            "jounce": jounce_mag,
        }
