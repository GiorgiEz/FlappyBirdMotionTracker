import numpy as np
from from_scratch.SavgolFilterCustom import SavgolFilterCustom


class TrajectoryAnalyzer:
    def __init__(self, fps):
        self.fps = fps

    def _finite_diff_abs(self, arr):
        """
        Compute absolute first differences multiplied by FPS.
        arr: N x 2 array of positions (x, y)
        Returns: speed (N x 2) but mostly y is used.
        """
        diff = arr[1:] - arr[:-1]
        speed = np.abs(diff) * self.fps
        speed = np.vstack(([0, 0], speed))  # first frame speed = 0
        return speed

    def compute_vel_acc_jerk_jounce(self, trajectory):
        """
        trajectory: list of (x, y) or None
        Returns full per-frame arrays for: speed, acceleration, jerk, jounce
        """

        if trajectory is None or len(trajectory) == 0:
            return {
                "speed": None,
                "acceleration": None,
                "jerk": None,
                "jounce": None,
            }

        traj = []
        last = None

        # --- 2. Convert Nones → previous valid value ---
        for p in trajectory:
            if p is None:
                if last is None:
                    traj.append(None)
                else:
                    traj.append(last.copy())
            else:
                try:
                    if len(p) != 2:
                        raise ValueError("Invalid point shape")

                    point = np.array(p, dtype=np.float32)

                    if np.any(np.isnan(point)):
                        raise ValueError("Point is NaN")

                    traj.append(point)
                    last = point.copy()

                except Exception:
                    if last is None:
                        traj.append(None)
                    else:
                        traj.append(last.copy())

        # --- 3. Final cleanup of Nones ---
        cleaned = []
        last = None
        for p in traj:
            if p is None:
                if last is None:
                    cleaned.append(np.array((0.0, 0.0), dtype=np.float32))
                else:
                    cleaned.append(last.copy())
            else:
                cleaned.append(p)
                last = p.copy()

        traj = np.array(cleaned, dtype=np.float32)

        # --- 4. Apply Savitzky–Golay smoothing to x & y separately ---
        try:
            x = traj[:, 0]
            y = traj[:, 1]

            win = min(21, len(traj) - (1 - len(traj) % 2))
            if win < 5:
                win = 5

            sg = SavgolFilterCustom(window_length=win, polyorder=3)
            x_smooth = sg.apply(x)
            y_smooth = sg.apply(y)

            traj = np.column_stack((x_smooth, y_smooth))
        except Exception:
            pass

        # --- 5. Derivatives (finite differences * FPS) ---
        try:
            vel = self._finite_diff_abs(traj)
            acc = self._finite_diff_abs(vel)
            jerk = self._finite_diff_abs(acc)
            jounce = self._finite_diff_abs(jerk)
        except Exception:
            return {
                "speed": None,
                "acceleration": None,
                "jerk": None,
                "jounce": None,
            }

        # --- 6. Convert to magnitudes ---
        speed = np.linalg.norm(vel, axis=1)
        accel_mag = np.linalg.norm(acc, axis=1)
        jerk_mag = np.linalg.norm(jerk, axis=1)
        jounce_mag = np.linalg.norm(jounce, axis=1)

        # Replace NaNs / inf
        speed = np.nan_to_num(speed)
        accel_mag = np.nan_to_num(accel_mag)
        jerk_mag = np.nan_to_num(jerk_mag)
        jounce_mag = np.nan_to_num(jounce_mag)

        return {
            "speed": speed,
            "acceleration": accel_mag,
            "jerk": jerk_mag,
            "jounce": jounce_mag,
        }
