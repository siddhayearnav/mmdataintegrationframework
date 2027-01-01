"""Opens the feature file but lets it create numpy arrays only, so a tampered file cannot run code."""

import pickle


class SafeUnpickler(pickle.Unpickler):
    def find_class(s, m, n):
        if m.split(".")[0] == "numpy" and n in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
            return super().find_class(m.replace("numpy.core", "numpy._core"), n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")


def load(folder):
    with open(f"{folder}/aligned_50.pkl", "rb") as f:
        return SafeUnpickler(f).load()
