import threading


class ComparisonStore:
    """
    Singleton for storing motion statistics from both implementations
    (from_scratch and built_in). Thread-safe.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)

                # Initialize storage dictionaries
                cls._instance.data = {
                    "from_scratch": {
                        "bird": None,
                        "top_pipe": None,
                        "bottom_pipe": None,
                    },
                    "built_in": {
                        "bird": None,
                        "top_pipe": None,
                        "bottom_pipe": None,
                    }
                }

            return cls._instance

    def store(self, impl_name, object_name, stats_dict):
        """
        Save statistics.
        impl_name: "from_scratch" or "built_in"
        object_name: "bird", "top_pipe", "bottom_pipe"
        stats_dict: dict with ["speed", "acceleration", "jerk", "jounce"]
        """
        if impl_name not in self.data:
            raise ValueError("Invalid implementation name")

        if object_name not in self.data[impl_name]:
            raise ValueError("Invalid object name")

        self.data[impl_name][object_name] = stats_dict

    def get(self, impl_name, object_name):
        return self.data[impl_name][object_name]
