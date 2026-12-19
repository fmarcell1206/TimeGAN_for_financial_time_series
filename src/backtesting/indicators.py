import numpy as np

class SimpleMovingAverage():
    def __init__(self, n: int): 
        self.n = n

    def calculate_sma(self, data: np.ndarray) -> np.ndarray:
        adj_close = data

        sma_windows = np.lib.stride_tricks.sliding_window_view(adj_close, self.n)

        sma_values = np.mean(sma_windows, axis = 1)

        padding = np.full(self.n - 1, np.nan, dtype=sma_values.dtype)

        return np.concatenate((padding, sma_values))